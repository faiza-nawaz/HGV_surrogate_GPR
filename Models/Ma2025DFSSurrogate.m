
classdef Ma2025DFSSurrogate < handle
    % Ma2025DFSSurrogate
    %
    % Adapted Double-Stage Fusion Surrogate (DFS)
    % based on Ma et al. (2025), Aerospace Science
    % and Technology, DOI: 10.1016/j.ast.2025.110382
    %
    % Inputs:
    %   Mach number
    %   Angle of attack (degrees)
    %
    % Outputs:
    %   Lift coefficient CL
    %   Drag coefficient CD
    %
    % Stage 1: Regression surrogate using SVR
    % Stage 2: Residual interpolation using GPR
    %
    % This is an adaptation, not an exact reproduction
    % of the complete published DFS implementation.

    properties
        regressionCL
        regressionCD

        residualCL
        residualCD

        isTrained = false
    end

    methods

        function train(obj, Mach, alphaDeg, CL, CD)

            % Convert inputs to column vectors
            Mach = Mach(:);
            alphaDeg = alphaDeg(:);
            CL = CL(:);
            CD = CD(:);

            % Check dimensions
            n = numel(Mach);

            assert(numel(alphaDeg) == n, ...
                'Mach and alpha sizes do not match.');

            assert(numel(CL) == n, ...
                'CL size does not match inputs.');

            assert(numel(CD) == n, ...
                'CD size does not match inputs.');

            assert(n >= 5, ...
                'At least five observations are required.');

            assert(all(isfinite([Mach; alphaDeg; CL; CD])), ...
                'Training data must be finite.');

            X = [Mach, alphaDeg];

            % ======================================
            % Stage 1: Regression surrogate
            % ======================================

            obj.regressionCL = fitrsvm( ...
                X, CL, ...
                'KernelFunction', 'gaussian', ...
                'KernelScale', 'auto', ...
                'Standardize', true);

            obj.regressionCD = fitrsvm( ...
                X, CD, ...
                'KernelFunction', 'gaussian', ...
                'KernelScale', 'auto', ...
                'Standardize', true);

            % Predict training observations
            CL_stage1 = predict(obj.regressionCL, X);
            CD_stage1 = predict(obj.regressionCD, X);

            % ======================================
            % Stage 2: Residual correction
            % ======================================

            errorCL = CL - CL_stage1;
            errorCD = CD - CD_stage1;

            % GPR with near-interpolating noise setting
            % to model local residual structure.
            %
            % Note: GPR remains a probabilistic regression
            % model; exact interpolation is not guaranteed.

            sigmaCL = max(std(errorCL) * 0.01, 1e-6);
            sigmaCD = max(std(errorCD) * 0.01, 1e-6);

            sigmaLowerBound = 1e-8;

            % MATLAB requires the initial Sigma to be at least
            % 0.001 above SigmaLowerBound.
            sigmaCL = max(sigmaCL, sigmaLowerBound + 0.001001);
            sigmaCD = max(sigmaCD, sigmaLowerBound + 0.001001);


            obj.residualCL = fitrgp( ...
                X, errorCL, ...
                'KernelFunction', 'ardsquaredexponential', ...
                'BasisFunction', 'constant', ...
                'Standardize', true, ...
                'Sigma', sigmaCL, ...
                'SigmaLowerBound', 1e-8, ...
                'FitMethod', 'exact', ...
                'PredictMethod', 'exact');

            obj.residualCD = fitrgp( ...
                X, errorCD, ...
                'KernelFunction', 'ardsquaredexponential', ...
                'BasisFunction', 'constant', ...
                'Standardize', true, ...
                'Sigma', sigmaCD, ...
                'SigmaLowerBound', 1e-8, ...
                'FitMethod', 'exact', ...
                'PredictMethod', 'exact');

            obj.isTrained = true;

        end

        function [CLpred, CDpred] = predict(obj, ...
                Mach, alphaDeg)

            assert(obj.isTrained, ...
                'Train the DFS model before prediction.');

            assert(numel(Mach) == numel(alphaDeg), ...
                'Input dimensions must match.');

            originalSize = size(Mach);

            X = [Mach(:), alphaDeg(:)];

            assert(all(isfinite(X(:))), ...
                'Prediction inputs must be finite.');

            % Stage 1 predictions
            CL_stage1 = predict(obj.regressionCL, X);
            CD_stage1 = predict(obj.regressionCD, X);

            % Stage 2 corrections
            CL_correction = predict(obj.residualCL, X);
            CD_correction = predict(obj.residualCD, X);

            % Final DFS predictions
            CLpred = CL_stage1 + CL_correction;
            CDpred = CD_stage1 + CD_correction;

            CLpred = reshape(CLpred, originalSize);
            CDpred = reshape(CDpred, originalSize);

        end

    end
end
