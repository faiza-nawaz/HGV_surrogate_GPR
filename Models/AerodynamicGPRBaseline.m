
classdef AerodynamicGPRBaseline < handle
    % AerodynamicGPRBaseline
    %
    % Gaussian Process Regression surrogate for
    % hypersonic aerodynamic lift and drag coefficients.
    %
    % Inputs:
    %   Mach     - Mach number
    %   alphaDeg - Angle of attack in degrees
    %
    % Outputs:
    %   CL      - Lift coefficient
    %   CD      - Drag coefficient
    %   sigmaCL - Predictive standard deviation of CL
    %   sigmaCD - Predictive standard deviation of CD
    %
    % Separate models are trained for CAV-L and CAV-H.

    properties
        CLModel
        CDModel
    end

    methods

        function obj = train(obj, Mach, alphaDeg, CL, CD)

            % Convert inputs to column vectors
            Mach = Mach(:);
            alphaDeg = alphaDeg(:);
            CL = CL(:);
            CD = CD(:);

            % Number of training observations
            n = numel(Mach);

            % Validate input dimensions
            assert(numel(alphaDeg) == n, ...
                'Mach and alpha must have equal lengths.');

            assert(numel(CL) == n, ...
                'Mach and CL must have equal lengths.');

            assert(numel(CD) == n, ...
                'Mach and CD must have equal lengths.');

            % Check for invalid numerical values
            trainingData = [Mach, alphaDeg, CL, CD];

            assert(all(isfinite(trainingData), 'all'), ...
                'Training data must contain finite values.');

            assert(n >= 5, ...
                'At least five training observations are required.');

            % Input matrix
            X = [Mach, alphaDeg];

            % Train GPR model for lift coefficient
            obj.CLModel = fitrgp(X, CL, ...
                'KernelFunction', 'ardsquaredexponential', ...
                'BasisFunction', 'constant', ...
                'Standardize', true, ...
                'FitMethod', 'exact', ...
                'PredictMethod', 'exact');

            % Train GPR model for drag coefficient
            obj.CDModel = fitrgp(X, CD, ...
                'KernelFunction', 'ardsquaredexponential', ...
                'BasisFunction', 'constant', ...
                'Standardize', true, ...
                'FitMethod', 'exact', ...
                'PredictMethod', 'exact');

        end

        function [CL, CD, sigmaCL, sigmaCD] = ...
                predict(obj, Mach, alphaDeg)

            % Ensure models have been trained
            assert(~isempty(obj.CLModel) && ...
                   ~isempty(obj.CDModel), ...
                   'Train the GPR models before prediction.');

            % Convert inputs to column vectors
            Mach = Mach(:);
            alphaDeg = alphaDeg(:);

            % Validate dimensions
            assert(numel(Mach) == numel(alphaDeg), ...
                'Mach and alpha must have equal lengths.');

            X = [Mach, alphaDeg];

            assert(all(isfinite(X), 'all'), ...
                'Prediction inputs must be finite.');

            % Predict lift coefficient and uncertainty
            [CL, sigmaCL] = predict(obj.CLModel, X);

            % Predict drag coefficient and uncertainty
            [CD, sigmaCD] = predict(obj.CDModel, X);

        end

    end
end
