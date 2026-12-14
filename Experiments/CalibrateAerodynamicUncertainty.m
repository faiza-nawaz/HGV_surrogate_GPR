
%% CalibrateAerodynamicUncertainty.m
% Experiment 6: Split-conformal uncertainty calibration
%
% Primary model:
%   FlexiblePhysicsConstrainedGPR
%
% Datasets:
%   CAV-L and CAV-H
%
% Evaluation:
%   - 30 repeated train/calibration/test splits
%   - Nominal vs calibrated prediction intervals
%   - Lift: additive residual space
%   - Drag: logarithmic residual space
%   - PICP and MPIW
%
% IMPORTANT:
% This evaluates RAW flexible GPR predictions.
% Gridwise monotonic projection is not applied.
%
% The analytical prior uses coefficients derived from
% the underlying observations. Consequently, this
% is internal validation, not independent validation.
%
% Split-conformal guarantees require exchangeability.
% The tiny calibration sets limit attainable coverage.

clear;
clc;
close all;

%% 1. Project paths

projectRoot = fileparts(fileparts(mfilename('fullpath')));

addpath(fullfile(projectRoot,'Models'));

dataFolder = fullfile(projectRoot,'Data');
resultsFolder = fullfile(projectRoot,'Results');
figuresFolder = fullfile(projectRoot,'Figures');

if ~exist(resultsFolder,'dir')
    mkdir(resultsFolder);
end

if ~exist(figuresFolder,'dir')
    mkdir(figuresFolder);
end

%% 2. Experiment settings

vehicles = {'CAV-L','CAV-H'};

dataFiles = { ...
    'CAVL_Observations.csv', ...
    'CAVH_Observations.csv'};

numSplits = 30;
baseSeed = 42;

targetCoverage = 0.80;
miscoverage = 1-targetCoverage;

% Gaussian quantile for central 80% interval
zNominal = 1.28155156554460;

epsilon = 1e-8;

% Approximately 50% train, 30% calibration, 20% test.
% Calibration and test counts are chosen explicitly
% to ensure sufficient calibration observations.

detailedRows = cell(0,12);

%% 3. Vehicle loop

for v = 1:numel(vehicles)

    vehicle = vehicles{v};

    T = readtable(fullfile(dataFolder,dataFiles{v}));

    M = T.Mach(:);
    alpha = T.AlphaDeg(:);
    CL = T.CL(:);
    CD = T.CD(:);

    n = numel(M);

    fprintf('\n====================================\n');
    fprintf('%s: CONFORMAL CALIBRATION\n',vehicle);
    fprintf('====================================\n');

    for s = 1:numSplits

        rng(baseSeed+s-1);

        %% 4. Random disjoint split
        %
        % Calibration observations must not be
        % used for model training.
        %
        % The split is randomized across all rows.
        % Alpha-group stratification is not imposed
        % because the dataset is extremely small.

        idx = randperm(n);

        nTrain = floor(0.50*n);
        nCal = floor(0.30*n);

        trainIdx = idx(1:nTrain);

        calIdx = idx(nTrain+1:nTrain+nCal);

        testIdx = idx(nTrain+nCal+1:end);

        Mtrain = M(trainIdx);
        Atrain = alpha(trainIdx);
        CLtrain = CL(trainIdx);
        CDtrain = CD(trainIdx);

        Mcal = M(calIdx);
        Acal = alpha(calIdx);
        CLcal = CL(calIdx);
        CDcal = CD(calIdx);

        Mtest = M(testIdx);
        Atest = alpha(testIdx);
        CLtest = CL(testIdx);
        CDtest = CD(testIdx);

        %% 5. Train flexible GPR

        model = FlexiblePhysicsConstrainedGPR(vehicle);

        model.train( ...
            Mtrain,Atrain,CLtrain,CDtrain);

        %% 6. Raw calibration predictions

        [CL0cal,CD0cal] = ...
            model.analyticalModel(Mcal,Acal);

        [rCLcal,sigmaCLcal] = predict( ...
            model.gpCL,[Mcal,Acal]);

        [zCDcal,sigmaLogCDcal] = predict( ...
            model.gpCD,[Mcal,Acal]);

        muCLcal = CL0cal+rCLcal;

        muLogCDcal = log(CD0cal)+zCDcal;

        %% 7. Raw test predictions

        [CL0test,CD0test] = ...
            model.analyticalModel(Mtest,Atest);

        [rCLtest,sigmaCLtest] = predict( ...
            model.gpCL,[Mtest,Atest]);

        [zCDtest,sigmaLogCDtest] = predict( ...
            model.gpCD,[Mtest,Atest]);

        muCLtest = CL0test+rCLtest;

        muLogCDtest = log(CD0test)+zCDtest;

        muCDtest = exp(muLogCDtest);

        %% 8. Calibration nonconformity scores
        %
        % Standardized absolute residuals.
        %
        % For drag, work in logarithmic space
        % to ensure positive interval endpoints.

        scoresCL = abs(CLcal-muCLcal) ./ ...
            max(sigmaCLcal,epsilon);

        scoresCD = abs(log(CDcal)-muLogCDcal) ./ ...
            max(sigmaLogCDcal,epsilon);

        scoresCL = sort(scoresCL);
        scoresCD = sort(scoresCD);

        nCalActual = numel(scoresCL);

        %% 9. Finite-sample conformal quantile
        %
        % Rank:
        % ceil((nCal+1)*(1-alpha)).
        %
        % If rank > nCal, the finite-sample
        % threshold is infinite.
        %
        % For nCal = 5 and target = 80%:
        % ceil(6*0.8) = 5, so finite threshold.

        rank = ceil( ...
            (nCalActual+1)*(1-miscoverage));

        if rank > nCalActual
            qCL = Inf;
            qCD = Inf;
        else
            qCL = scoresCL(rank);
            qCD = scoresCD(rank);
        end

        %% 10. Nominal prediction intervals

        nominalCLLower = ...
            muCLtest-zNominal.*sigmaCLtest;

        nominalCLUpper = ...
            muCLtest+zNominal.*sigmaCLtest;

        nominalCDLower = exp( ...
            muLogCDtest-zNominal.*sigmaLogCDtest);

        nominalCDUpper = exp( ...
            muLogCDtest+zNominal.*sigmaLogCDtest);

        %% 11. Conformal prediction intervals

        calibratedCLLower = ...
            muCLtest-qCL.*sigmaCLtest;

        calibratedCLUpper = ...
            muCLtest+qCL.*sigmaCLtest;

        calibratedCDLower = exp( ...
            muLogCDtest-qCD.*sigmaLogCDtest);

        calibratedCDUpper = exp( ...
            muLogCDtest+qCD.*sigmaLogCDtest);

        %% 12. Calculate metrics

        coefficientNames = {'CL','CD'};

        truth = {CLtest,CDtest};

        predictions = {muCLtest,muCDtest};

        nominalLower = { ...
            nominalCLLower,nominalCDLower};

        nominalUpper = { ...
            nominalCLUpper,nominalCDUpper};

        calibratedLower = { ...
            calibratedCLLower,calibratedCDLower};

        calibratedUpper = { ...
            calibratedCLUpper,calibratedCDUpper};

        thresholds = [qCL,qCD];

        for c = 1:2

            y = truth{c}(:);
            mu = predictions{c}(:);

            lowerNom = nominalLower{c}(:);
            upperNom = nominalUpper{c}(:);

            lowerCal = calibratedLower{c}(:);
            upperCal = calibratedUpper{c}(:);

            nominalCovered = ...
                (y >= lowerNom) & (y <= upperNom);

            calibratedCovered = ...
                (y >= lowerCal) & (y <= upperCal);

            nominalPICP = mean(nominalCovered);
            calibratedPICP = mean(calibratedCovered);

            nominalMPIW = mean(upperNom-lowerNom);
            calibratedMPIW = mean(upperCal-lowerCal);

            rmse = sqrt(mean((mu-y).^2));

            detailedRows(end+1,:) = { ...
                vehicle, ...
                s, ...
                coefficientNames{c}, ...
                numel(trainIdx), ...
                numel(calIdx), ...
                numel(testIdx), ...
                rmse, ...
                nominalPICP, ...
                calibratedPICP, ...
                nominalMPIW, ...
                calibratedMPIW, ...
                thresholds(c)};

        end

        fprintf('Split %2d/%d completed.\n', ...
            s,numSplits);

    end

end

%% 13. Save detailed results

detailTable = cell2table(detailedRows, ...
    'VariableNames',{ ...
    'Vehicle', ...
    'Split', ...
    'Coefficient', ...
    'NTrain', ...
    'NCalibration', ...
    'NTest', ...
    'RMSE', ...
    'NominalPICP', ...
    'CalibratedPICP', ...
    'NominalMPIW', ...
    'CalibratedMPIW', ...
    'ConformalThreshold'});

detailFile = fullfile(resultsFolder, ...
    'ConformalCalibration_Detailed.csv');

writetable(detailTable,detailFile);

%% 14. Summary statistics

summaryRows = cell(0,9);

for v = 1:numel(vehicles)

    for c = 1:2

        coefficientNames = {'CL','CD'};

        idx = ...
            strcmp(detailTable.Vehicle,vehicles{v}) & ...
            strcmp(detailTable.Coefficient, ...
                coefficientNames{c});

        subset = detailTable(idx,:);

        summaryRows(end+1,:) = { ...
            vehicles{v}, ...
            coefficientNames{c}, ...
            mean(subset.RMSE), ...
            mean(subset.NominalPICP), ...
            mean(subset.CalibratedPICP), ...
            mean(subset.NominalMPIW), ...
            mean(subset.CalibratedMPIW), ...
            std(subset.CalibratedPICP), ...
            mean(subset.ConformalThreshold)};

    end

end

summaryTable = cell2table(summaryRows, ...
    'VariableNames',{ ...
    'Vehicle', ...
    'Coefficient', ...
    'MeanRMSE', ...
    'NominalPICP', ...
    'CalibratedPICP', ...
    'NominalMPIW', ...
    'CalibratedMPIW', ...
    'StdCalibratedPICP', ...
    'MeanConformalThreshold'});

summaryFile = fullfile(resultsFolder, ...
    'ConformalCalibration_Summary.csv');

writetable(summaryTable,summaryFile);

%% 15. Display final results

fprintf('\n====================================\n');
fprintf('CONFORMAL CALIBRATION COMPLETED\n');
fprintf('====================================\n');

disp(summaryTable);

fprintf('\nDetailed results saved to:\n%s\n', ...
    detailFile);

fprintf('\nSummary results saved to:\n%s\n', ...
    summaryFile);
