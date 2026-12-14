
%% ValidateUncertaintyCalibration.m
% Experiment 5A: Nominal uncertainty validation
%
% Evaluates:
%   1. PhysicsInformedAerodynamicGPR
%   2. PhysicsConstrainedAerodynamicGPR
%   3. FlexiblePhysicsConstrainedGPR
%
% Metrics:
%   - RMSE
%   - Prediction Interval Coverage Probability (PICP)
%   - Mean Prediction Interval Width (MPIW)
%   - Nominal coverage error
%
% Uses 30 repeated stratified 70/30 train/test splits.
%
% IMPORTANT:
% This experiment evaluates NOMINAL uncertainty.
% No calibration is performed.
%
% Intervals are Gaussian-style diagnostic intervals.
% They are not guaranteed calibrated prediction intervals.
%
% For the flexible model, raw GPR predictions are used,
% without gridwise monotonic projection.
%
% Fixed analytical priors were fitted using the underlying
% observations. Results are not independent validation.

clear;
clc;
close all;

%% 1. Project directories

projectRoot = fileparts(fileparts(mfilename('fullpath')));

addpath(fullfile(projectRoot,'Models'));

dataFolder = fullfile(projectRoot,'Data');
resultsFolder = fullfile(projectRoot,'Results');

if ~exist(resultsFolder,'dir')
    mkdir(resultsFolder);
end

%% 2. Experiment settings

vehicles = {'CAV-L','CAV-H'};

dataFiles = { ...
    'CAVL_Observations.csv', ...
    'CAVH_Observations.csv'};

modelNames = { ...
    'Unconstrained', ...
    'MachOnlyConstrained', ...
    'FlexibleConstrained'};

numSplits = 30;
trainFraction = 0.70;
baseSeed = 42;

nominalCoverage = 0.95;
zValue = 1.95996398454005;

% Store one row per vehicle, split, model, coefficient
results = cell(0,11);

%% 3. Repeated validation

for v = 1:numel(vehicles)

    vehicle = vehicles{v};

    T = readtable(fullfile(dataFolder,dataFiles{v}));

    M = T.Mach(:);
    alpha = T.AlphaDeg(:);
    CL = T.CL(:);
    CD = T.CD(:);

    fprintf('\n====================================\n');
    fprintf('%s: NOMINAL UNCERTAINTY VALIDATION\n',vehicle);
    fprintf('====================================\n');

    for s = 1:numSplits

        rng(baseSeed+s-1);

        %% Stratified train/test split

        trainIdx = false(size(M));
        testIdx = false(size(M));

        alphaGroups = unique(alpha);

        for a = 1:numel(alphaGroups)

            idx = find(alpha == alphaGroups(a));

            idx = idx(randperm(numel(idx)));

            n = numel(idx);

            if n == 1
                nTrain = 1;
            else
                nTrain = max(1,min(n-1, ...
                    floor(trainFraction*n)));
            end

            trainIdx(idx(1:nTrain)) = true;

            if nTrain < n
                testIdx(idx(nTrain+1:end)) = true;
            end

        end

        Mtrain = M(trainIdx);
        Atrain = alpha(trainIdx);
        CLtrain = CL(trainIdx);
        CDtrain = CD(trainIdx);

        Mtest = M(testIdx);
        Atest = alpha(testIdx);
        CLtest = CL(testIdx);
        CDtest = CD(testIdx);

        %% Train models

        model1 = PhysicsInformedAerodynamicGPR(vehicle);
        model1.train(Mtrain,Atrain,CLtrain,CDtrain);

        model2 = PhysicsConstrainedAerodynamicGPR(vehicle);
        model2.train(Mtrain,Atrain,CLtrain,CDtrain);

        model3 = FlexiblePhysicsConstrainedGPR(vehicle);
        model3.train(Mtrain,Atrain,CLtrain,CDtrain);

        models = {model1,model2,model3};

        %% Evaluate each model

        for k = 1:3

            model = models{k};

            if k < 3

                [CLhat,CDhat,sigmaCL,sigmaCD] = ...
                    model.predict(Mtest,Atest);

            else

                % Raw flexible GPR prediction,
                % without monotonic projection.

                [CL0,CD0] = ...
                    model3.analyticalModel(Mtest,Atest);

                [rCL,sigmaCL] = predict( ...
                    model3.gpCL,[Mtest,Atest]);

                [zCD,sigmaLogCD] = predict( ...
                    model3.gpCD,[Mtest,Atest]);

                CLhat = CL0+rCL;

                CDhat = CD0.*exp(zCD);

                sigmaCD = CDhat.*sqrt( ...
                    exp(sigmaLogCD.^2).* ...
                    (exp(sigmaLogCD.^2)-1));

            end

            CLhat = CLhat(:);
            CDhat = CDhat(:);
            sigmaCL = sigmaCL(:);
            sigmaCD = sigmaCD(:);

            %% Evaluate lift and drag separately

            truth = {CLtest,CDtest};
            prediction = {CLhat,CDhat};
            uncertainty = {sigmaCL,sigmaCD};
            coefficientNames = {'CL','CD'};

            for c = 1:2

                y = truth{c}(:);
                mu = prediction{c}(:);
                sigma = uncertainty{c}(:);

                % Check numerical validity
                if any(~isfinite(mu)) || ...
                        any(~isfinite(sigma)) || ...
                        any(sigma < 0)

                    error(['Invalid prediction or uncertainty: ' ...
                        vehicle ', split ' num2str(s) ...
                        ', model ' modelNames{k}]);

                end

                % Nominal Gaussian interval
                lower = mu-zValue.*sigma;
                upper = mu+zValue.*sigma;

                covered = (y >= lower) & (y <= upper);

                picp = mean(covered);
                mpiw = mean(upper-lower);

                rmse = sqrt(mean((mu-y).^2));

                coverageError = abs( ...
                    picp-nominalCoverage);

                results(end+1,:) = { ...
                    vehicle, ...
                    s, ...
                    modelNames{k}, ...
                    coefficientNames{c}, ...
                    numel(y), ...
                    rmse, ...
                    picp, ...
                    mpiw, ...
                    coverageError, ...
                    mean(sigma), ...
                    sum(covered)};

            end

        end

        fprintf('Split %2d/%d completed.\n', ...
            s,numSplits);

    end

end

%% 4. Detailed results

detailTable = cell2table(results, ...
    'VariableNames',{ ...
    'Vehicle', ...
    'Split', ...
    'Model', ...
    'Coefficient', ...
    'NTest', ...
    'RMSE', ...
    'PICP', ...
    'MPIW', ...
    'CoverageError', ...
    'MeanSigma', ...
    'CoveredCount'});

detailFile = fullfile(resultsFolder, ...
    'NominalUncertainty_Detailed.csv');

writetable(detailTable,detailFile);

%% 5. Summary statistics

summaryRows = cell(0,10);

for v = 1:numel(vehicles)

    for k = 1:numel(modelNames)

        for c = 1:2

            coefficientNames = {'CL','CD'};

            idx = ...
                strcmp(detailTable.Vehicle,vehicles{v}) & ...
                strcmp(detailTable.Model,modelNames{k}) & ...
                strcmp(detailTable.Coefficient, ...
                    coefficientNames{c});

            subset = detailTable(idx,:);

            % Aggregate test-point coverage over splits.
            % Repeated observations are not independent.
            pooledCoverage = ...
                sum(subset.CoveredCount) / ...
                sum(subset.NTest);

            summaryRows(end+1,:) = { ...
                vehicles{v}, ...
                modelNames{k}, ...
                coefficientNames{c}, ...
                mean(subset.RMSE), ...
                std(subset.RMSE), ...
                mean(subset.PICP), ...
                pooledCoverage, ...
                mean(subset.MPIW), ...
                mean(subset.CoverageError), ...
                mean(subset.MeanSigma)};

        end

    end

end

summaryTable = cell2table(summaryRows, ...
    'VariableNames',{ ...
    'Vehicle', ...
    'Model', ...
    'Coefficient', ...
    'MeanRMSE', ...
    'StdRMSE', ...
    'MeanPICP', ...
    'PooledPICP', ...
    'MeanMPIW', ...
    'MeanCoverageError', ...
    'MeanSigma'});

summaryFile = fullfile(resultsFolder, ...
    'NominalUncertainty_Summary.csv');

writetable(summaryTable,summaryFile);

%% 6. Display final results

fprintf('\n====================================\n');
fprintf('NOMINAL UNCERTAINTY VALIDATION COMPLETED\n');
fprintf('====================================\n');

disp(summaryTable);

fprintf('\nDetailed results saved to:\n%s\n',detailFile);

fprintf('\nSummary results saved to:\n%s\n',summaryFile);
