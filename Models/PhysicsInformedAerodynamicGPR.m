
classdef PhysicsInformedAerodynamicGPR < handle
    % PhysicsInformedAerodynamicGPR
    %
    % Physics-informed residual Gaussian Process Regression
    % for hypersonic aerodynamic coefficient modeling.
    %
    % Inputs:
    %   Mach     - Mach number
    %   alphaDeg - Angle of attack in degrees
    %
    % Outputs:
    %   CL, CD       - Predicted aerodynamic coefficients
    %   sigmaCL      - Predictive standard deviation for CL
    %   sigmaCD      - Predictive standard deviation for CD
    %
    % The model combines published analytical aerodynamic
    % relationships with learned GPR residual corrections.
    %
    % CAV-L and CAV-H are modeled independently.

    properties
        VehicleType
        CLModel
        CDModel
    end

    methods

        %% Constructor
        function obj = PhysicsInformedAerodynamicGPR(vehicleType)

            vehicleType = upper(string(vehicleType));

            assert(isscalar(vehicleType) && ...
                any(vehicleType == ["CAV-L", "CAV-H"]), ...
                'Vehicle type must be CAV-L or CAV-H.');

            obj.VehicleType = vehicleType;

        end

        %% Published analytical aerodynamic model
        function [CL, CD] = analyticalModel(obj, Mach, alphaDeg)

            Mach = Mach(:);
            alphaDeg = alphaDeg(:);

            assert(numel(Mach) == numel(alphaDeg), ...
                'Mach and alpha must have equal lengths.');

            assert(all(isfinite([Mach, alphaDeg]), 'all'), ...
                'Inputs must contain finite values.');

            switch obj.VehicleType

                case "CAV-L"

                    CL = 0.0366 .* alphaDeg ...
                        + 0.2664 .* exp(-0.20 .* Mach) ...
                        - 0.1177;

                    CD = 0.000753 .* alphaDeg.^2 ...
                        + 0.27 .* exp(-0.407 .* Mach) ...
                        + 0.0442;

                case "CAV-H"

                    CL = 0.0513 .* alphaDeg ...
                        + 0.2945 .* exp(-0.1028 .* Mach) ...
                        - 0.2317;

                    CD = 0.000724 .* alphaDeg.^2 ...
                        + 0.406 .* exp(-0.323 .* Mach) ...
                        + 0.024;

            end

        end

        %% Train residual GPR models
        function obj = train(obj, Mach, alphaDeg, CL, CD)

            Mach = Mach(:);
            alphaDeg = alphaDeg(:);
            CL = CL(:);
            CD = CD(:);

            n = numel(Mach);

            assert(numel(alphaDeg) == n && ...
                   numel(CL) == n && numel(CD) == n, ...
                   'Training inputs must have equal lengths.');

            assert(n >= 5, ...
                'At least five training observations are required.');

            assert(all(isfinite([Mach, alphaDeg, CL, CD]), 'all'), ...
                'Training data must contain finite values.');

            % Evaluate analytical aerodynamic predictions
            [CLphysics, CDphysics] = ...
                obj.analyticalModel(Mach, alphaDeg);

            % Compute residuals relative to analytical model
            residualCL = CL - CLphysics;
            residualCD = CD - CDphysics;

            X = [Mach, alphaDeg];

            % Learn lift coefficient residuals
            obj.CLModel = fitrgp(X, residualCL, ...
                'KernelFunction', 'ardsquaredexponential', ...
                'BasisFunction', 'constant', ...
                'Standardize', true, ...
                'FitMethod', 'exact', ...
                'PredictMethod', 'exact');

            % Learn drag coefficient residuals
            obj.CDModel = fitrgp(X, residualCD, ...
                'KernelFunction', 'ardsquaredexponential', ...
                'BasisFunction', 'constant', ...
                'Standardize', true, ...
                'FitMethod', 'exact', ...
                'PredictMethod', 'exact');

        end

        %% Predict aerodynamic coefficients
        function [CL, CD, sigmaCL, sigmaCD] = ...
                predict(obj, Mach, alphaDeg)

            assert(~isempty(obj.CLModel) && ...
                   ~isempty(obj.CDModel), ...
                   'Train the model before prediction.');

            Mach = Mach(:);
            alphaDeg = alphaDeg(:);

            assert(numel(Mach) == numel(alphaDeg), ...
                'Mach and alpha must have equal lengths.');

            % Published analytical predictions
            [CLphysics, CDphysics] = ...
                obj.analyticalModel(Mach, alphaDeg);

            X = [Mach, alphaDeg];

            % Predict learned residual corrections
            [residualCL, sigmaCL] = ...
                predict(obj.CLModel, X);

            [residualCD, sigmaCD] = ...
                predict(obj.CDModel, X);

            % Combine physics-based prediction and residual GPR
            CL = CLphysics + residualCL;
            CD = CDphysics + residualCD;

        end

    end
end
