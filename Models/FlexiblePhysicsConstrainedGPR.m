
classdef FlexiblePhysicsConstrainedGPR < handle
    % FlexiblePhysicsConstrainedGPR
    %
    % Two-input aerodynamic residual GPR with monotonic
    % projection over a specified angle-of-attack grid.
    %
    % Vehicle: CAV-L or CAV-H
    %
    % Inputs:
    %   Mach number
    %   Angle of attack (degrees)
    %
    % Outputs:
    %   CL, CD, nominal sigmaCL, sigmaCD
    %
    % Constraints on projected grid:
    %   CD > 0
    %   dCL/dalpha >= 0
    %   dCD/dalpha >= 0
    %
    % Requires:
    %   Statistics and Machine Learning Toolbox
    %
    % IMPORTANT:
    %   predict() projects the complete set of supplied
    %   angles independently for each Mach value.
    %   Predictions may therefore depend on the query grid.
    %
    %   Returned uncertainties are pre-projection GPR
    %   uncertainties and are not calibrated.

    properties
        vehicleType
        gpCL
        gpCD
        isTrained = false
        minDrag = 1e-8
    end

    methods

        %% Constructor
        function obj = FlexiblePhysicsConstrainedGPR(vehicleType)

            vehicleType = upper(string(vehicleType));

            if ~isscalar(vehicleType) || ...
                    ~ismember(vehicleType,["CAV-L","CAV-H"])
                error('Vehicle must be CAV-L or CAV-H.');
            end

            obj.vehicleType = vehicleType;

        end

        %% Analytical aerodynamic model
        function [CL0,CD0] = analyticalModel(obj,M,alphaDeg)

            if ~isequal(size(M),size(alphaDeg))
                error('Mach and alphaDeg sizes must match.');
            end

            M = M(:);
            alphaDeg = alphaDeg(:);

            if obj.vehicleType == "CAV-L"

                CL0 = 0.0366.*alphaDeg + ...
                    0.2664.*exp(-0.20.*M) - 0.1177;

                CD0 = 0.000753.*alphaDeg.^2 + ...
                    0.27.*exp(-0.407.*M) + 0.0442;

            else

                CL0 = 0.0513.*alphaDeg + ...
                    0.2945.*exp(-0.1028.*M) - 0.2317;

                CD0 = 0.000724.*alphaDeg.^2 + ...
                    0.406.*exp(-0.323.*M) + 0.024;

            end
        end

        %% Train two-input residual GPR
        function train(obj,M,alphaDeg,CL,CD)

            M = M(:);
            alphaDeg = alphaDeg(:);
            CL = CL(:);
            CD = CD(:);

            n = numel(M);

            if any([numel(alphaDeg),numel(CL),numel(CD)] ~= n)
                error('Training vector lengths must match.');
            end

            if any(~isfinite([M;alphaDeg;CL;CD]))
                error('Training data contain invalid values.');
            end

            if any(M <= 0) || any(alphaDeg < 0)
                error('Requires Mach > 0 and alpha >= 0.');
            end

            if any(CD <= 0)
                error('Observed CD must be positive.');
            end

            [CL0,CD0] = obj.analyticalModel(M,alphaDeg);

            residualCL = CL-CL0;

            % Train drag correction in log-ratio space.
            logRatioCD = log(CD./CD0);

            X = [M,alphaDeg];

            obj.gpCL = fitrgp(X,residualCL, ...
                'KernelFunction','ardsquaredexponential', ...
                'BasisFunction','constant', ...
                'Standardize',true, ...
                'FitMethod','exact', ...
                'PredictMethod','exact');

            obj.gpCD = fitrgp(X,logRatioCD, ...
                'KernelFunction','ardsquaredexponential', ...
                'BasisFunction','constant', ...
                'Standardize',true, ...
                'FitMethod','exact', ...
                'PredictMethod','exact');

            obj.isTrained = true;

        end

        %% Predict with gridwise monotonic projection
        function [CL,CD,sigmaCL,sigmaCD] = ...
                predict(obj,M,alphaDeg)

            if ~obj.isTrained
                error('Train the model first.');
            end

            if ~isequal(size(M),size(alphaDeg))
                error('Mach and alphaDeg sizes must match.');
            end

            outputSize = size(M);

            M = M(:);
            alphaDeg = alphaDeg(:);

            if any(~isfinite([M;alphaDeg])) || ...
                    any(M <= 0) || any(alphaDeg < 0)
                error('Requires finite Mach > 0 and alpha >= 0.');
            end

            [CL0,CD0] = obj.analyticalModel(M,alphaDeg);

            [rCL,sigmaCL] = predict( ...
                obj.gpCL,[M,alphaDeg]);

            [zCD,sigmaLogCD] = predict( ...
                obj.gpCD,[M,alphaDeg]);

            CL = CL0+rCL;
            CD = CD0.*exp(zCD);

            % Nominal uncertainty before projection
            sigmaCD = CD.*sqrt( ...
                exp(sigmaLogCD.^2).* ...
                (exp(sigmaLogCD.^2)-1));

            %% Monotonic projection
            %
            % Each Mach value is treated separately.
            % Sort the corresponding alpha values.
            % Apply cumulative maximum to enforce
            % nondecreasing CL and CD.
            %
            % This is a simple feasible projection,
            % not a minimum-distance isotonic regression.

            uniqueMach = unique(M);

            for k = 1:numel(uniqueMach)

                idx = find(M == uniqueMach(k));

                if numel(idx) < 2
                    continue;
                end

                [~,order] = sort(alphaDeg(idx));

                sortedIdx = idx(order);

                CL(sortedIdx) = cummax(CL(sortedIdx));

                CD(sortedIdx) = max( ...
                    cummax(CD(sortedIdx)),obj.minDrag);

            end

            CD = max(CD,obj.minDrag);

            %% Restore original dimensions
            CL = reshape(CL,outputSize);
            CD = reshape(CD,outputSize);

            sigmaCL = reshape(sigmaCL,outputSize);
            sigmaCD = reshape(sigmaCD,outputSize);

        end

        %% Predict without monotonicity projection
        function [CL,CD,sigmaCL,sigmaCD,sigmaLogCD] = ...
                predictRaw(obj,M,alphaDeg)

            if ~obj.isTrained
                error('Train the model first.');
            end

            if ~isequal(size(M),size(alphaDeg))
                error('Mach and alphaDeg sizes must match.');
            end

            outputSize = size(M);
            M = M(:);
            alphaDeg = alphaDeg(:);

            if any(~isfinite([M;alphaDeg])) || ...
                    any(M <= 0) || any(alphaDeg < 0)
                error('Requires finite Mach > 0 and alpha >= 0.');
            end

            [CL0,CD0] = obj.analyticalModel(M,alphaDeg);
            [rCL,sigmaCL] = predict(obj.gpCL,[M,alphaDeg]);
            [zCD,sigmaLogCD] = predict(obj.gpCD,[M,alphaDeg]);

            CL = CL0 + rCL;
            CD = CD0 .* exp(zCD);

            % Nominal, uncalibrated uncertainty before projection.
            sigmaCD = CD .* sqrt( ...
                exp(sigmaLogCD.^2) .* ...
                (exp(sigmaLogCD.^2)-1));

            CL = reshape(CL,outputSize);
            CD = reshape(CD,outputSize);
            sigmaCL = reshape(sigmaCL,outputSize);
            sigmaCD = reshape(sigmaCD,outputSize);
            sigmaLogCD = reshape(sigmaLogCD,outputSize);
        end

    end
end
