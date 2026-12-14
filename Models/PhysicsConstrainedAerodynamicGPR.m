
classdef PhysicsConstrainedAerodynamicGPR < handle
    % PhysicsConstrainedAerodynamicGPR
    %
    % Constraint-preserving aerodynamic surrogate
    % for CAV-L and CAV-H configurations.
    %
    % Inputs:
    %   Mach     : Mach number
    %   alphaDeg : Angle of attack in degrees
    %
    % Outputs:
    %   CL       : Predicted lift coefficient
    %   CD       : Predicted drag coefficient
    %   sigmaCL  : Nominal lift prediction uncertainty
    %   sigmaCD  : Nominal drag prediction uncertainty
    %
    % Constraints:
    %   CD > 0
    %   dCL/dalpha >= 0
    %   dCD/dalpha >= 0, for alpha >= 0
    %
    % IMPORTANT:
    %   Residual corrections depend only on Mach.
    %   This preserves the analytical alpha derivatives,
    %   but limits the model's ability to learn
    %   alpha-dependent discrepancies.
    %
    %   This model is not a general derivative-constrained GP.
    %   Uncertainty estimates are nominal, not calibrated.

    properties
        vehicleType
        gpCL
        gpCD
        isTrained = false
    end

    methods

        %% Constructor
        function obj = PhysicsConstrainedAerodynamicGPR(vehicleType)

            vehicleType = upper(string(vehicleType));

            if ~isscalar(vehicleType) || ...
                    ~ismember(vehicleType,["CAV-L","CAV-H"])

                error('Vehicle type must be CAV-L or CAV-H.');
            end

            obj.vehicleType = vehicleType;

        end

        %% Analytical aerodynamic model
        function [CL0,CD0] = analyticalModel(obj,M,alphaDeg)

            if ~isequal(size(M),size(alphaDeg))
                error('Mach and alphaDeg must have equal sizes.');
            end

            if any(~isfinite(M(:))) || ...
                    any(~isfinite(alphaDeg(:)))
                error('Inputs must be finite.');
            end

            if any(M(:) <= 0)
                error('Mach number must be positive.');
            end

            M = M(:);
            alphaDeg = alphaDeg(:);

            switch obj.vehicleType

                case "CAV-L"

                    CL0 = 0.0366 .* alphaDeg + ...
                        0.2664 .* exp(-0.20 .* M) - 0.1177;

                    CD0 = 0.000753 .* alphaDeg.^2 + ...
                        0.27 .* exp(-0.407 .* M) + 0.0442;

                case "CAV-H"

                    CL0 = 0.0513 .* alphaDeg + ...
                        0.2945 .* exp(-0.1028 .* M) - 0.2317;

                    CD0 = 0.000724 .* alphaDeg.^2 + ...
                        0.406 .* exp(-0.323 .* M) + 0.024;

            end

        end

        %% Train constrained surrogate
        function train(obj,M,alphaDeg,CL,CD)

            M = M(:);
            alphaDeg = alphaDeg(:);
            CL = CL(:);
            CD = CD(:);

            n = numel(M);

            if numel(alphaDeg) ~= n || ...
                    numel(CL) ~= n || ...
                    numel(CD) ~= n

                error('Training vector lengths must match.');
            end

            if n < 3
                error('At least three training observations required.');
            end

            if any(~isfinite([M;alphaDeg;CL;CD]))
                error('Training data contain non-finite values.');
            end

            if any(M <= 0)
                error('Mach number must be positive.');
            end

            if any(alphaDeg < 0)
                error(['This constrained model requires ' ...
                    'nonnegative angles of attack.']);
            end

            if any(CD <= 0)
                error(['Observed drag coefficients must ' ...
                    'be strictly positive.']);
            end

            %% Evaluate analytical prior

            [CL0,CD0] = obj.analyticalModel(M,alphaDeg);

            if any(CD0 <= 0)
                error('Analytical drag must be positive.');
            end

            %% Lift residual (additive)

            residualCL = CL - CL0;

            %% Drag residual (multiplicative log-ratio)
            %
            % zD = log(CD_observed / CD_analytical)
            %
            % CD_predicted = CD_analytical * exp(zD_predicted)
            %
            % Since zD depends only on Mach, the
            % analytical drag alpha-dependence is preserved.

            logRatioCD = log(CD ./ CD0);

            %% Fit GPR models
            %
            % The models learn Mach-dependent corrections.
            % A squared-exponential kernel provides smooth
            % predictions over the training domain.

            obj.gpCL = fitrgp( ...
                M,residualCL, ...
                'KernelFunction','squaredexponential', ...
                'BasisFunction','constant', ...
                'Standardize',true, ...
                'FitMethod','exact', ...
                'PredictMethod','exact');

            obj.gpCD = fitrgp( ...
                M,logRatioCD, ...
                'KernelFunction','squaredexponential', ...
                'BasisFunction','constant', ...
                'Standardize',true, ...
                'FitMethod','exact', ...
                'PredictMethod','exact');

            obj.isTrained = true;

        end

        %% Predict aerodynamic coefficients
        function [CL,CD,sigmaCL,sigmaCD] = ...
                predict(obj,M,alphaDeg)

            if ~obj.isTrained
                error('Train the model before prediction.');
            end

            if ~isequal(size(M),size(alphaDeg))
                error('Mach and alphaDeg must have equal sizes.');
            end

            originalSize = size(M);

            M = M(:);
            alphaDeg = alphaDeg(:);

            if any(~isfinite([M;alphaDeg]))
                error('Prediction inputs must be finite.');
            end

            if any(M <= 0)
                error('Mach number must be positive.');
            end

            if any(alphaDeg < 0)
                error(['Drag monotonicity is guaranteed ' ...
                    'only for alpha >= 0 degrees.']);
            end

            %% Analytical model

            [CL0,CD0] = obj.analyticalModel(M,alphaDeg);

            %% GPR corrections and uncertainties

            [rCL,sigmaCL] = predict(obj.gpCL,M);

            [zCD,sigmaLogCD] = predict(obj.gpCD,M);

            %% Constrained lift prediction
            %
            % CL = CL0(M,alpha) + rCL(M)
            %
            % dCL/dalpha = dCL0/dalpha > 0

            CL = CL0 + rCL;

            %% Constrained drag prediction
            %
            % CD = CD0(M,alpha) * exp(zCD(M))
            %
            % Since CD0 > 0:
            % CD > 0
            %
            % dCD/dalpha =
            % exp(zCD) * dCD0/dalpha >= 0
            % for alpha >= 0.

            CD = CD0 .* exp(zCD);

            %% Nominal drag uncertainty
            %
            % If the latent log-ratio has Gaussian
            % predictive uncertainty sigmaLogCD,
            % the transformed drag is lognormal.
            %
            % The returned CD is the predictive median.
            %
            % sigmaCD is the corresponding standard
            % deviation under the lognormal assumption.
            %
            % These values are not calibrated.

            varianceLogCD = sigmaLogCD.^2;

            sigmaCD = CD .* sqrt( ...
                exp(varianceLogCD) .* ...
                (exp(varianceLogCD)-1));

            %% Restore input dimensions

            CL = reshape(CL,originalSize);
            CD = reshape(CD,originalSize);

            sigmaCL = reshape(sigmaCL,originalSize);
            sigmaCD = reshape(sigmaCD,originalSize);

        end

    end
end

