
%% RunGPRRepeatedCrossValidation.m
% Repeated holdout validation of aerodynamic GPR
% CAV-L and CAV-H are evaluated separately.

clear;
clc;
close all;

fprintf('===== Repeated GPR Cross-Validation =====\n');

%% Project paths
experimentFolder = fileparts(mfilename('fullpath'));
projectRoot = fileparts(experimentFolder);

addpath(genpath(projectRoot));

dataFolder = fullfile(projectRoot, 'Data');
resultsFolder = fullfile(projectRoot, 'Results');

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

%% Experimental configuration
numRepeats = 30;
trainFraction = 0.70;
randomSeed = 42;

rng(randomSeed, 'twister');

datasets = {
    'CAV-L', 'CAVL_Observations.csv';
    'CAV-H', 'CAVH_Observations.csv'
};

allResults = table();

%% Evaluate each vehicle
for k = 1:size(datasets, 1)

    vehicleName = datasets{k, 1};
    filePath = fullfile(dataFolder, datasets{k, 2});

    assert(isfile(filePath), ...
        'Missing dataset: %s', filePath);

    T = readtable(filePath);

    Mach = T.Mach(:);
    alphaDeg = T.AlphaDeg(:);
    CL = T.CL(:);
    CD = T.CD(:);

    n = numel(Mach);
    nTrain = floor(trainFraction * n);

    fprintf('\n--- %s ---\n', vehicleName);
    fprintf('Observations: %d\n', n);
    fprintf('Repeated splits: %d\n', numRepeats);

    rmseCL = zeros(numRepeats, 1);
    rmseCD = zeros(numRepeats, 1);
    maeCL = zeros(numRepeats, 1);
    maeCD = zeros(numRepeats, 1);

    coverageCL = zeros(numRepeats, 1);
    coverageCD = zeros(numRepeats, 1);

    for r = 1:numRepeats

        indices = randperm(n);

        trainIdx = indices(1:nTrain);
        testIdx = indices(nTrain+1:end);

        model = AerodynamicGPRBaseline();

        model = model.train( ...
            Mach(trainIdx), alphaDeg(trainIdx), ...
            CL(trainIdx), CD(trainIdx));

        [CLpred, CDpred, sigmaCL, sigmaCD] = ...
            model.predict(Mach(testIdx), alphaDeg(testIdx));

        errCL = CLpred - CL(testIdx);
        errCD = CDpred - CD(testIdx);

        rmseCL(r) = sqrt(mean(errCL.^2));
        rmseCD(r) = sqrt(mean(errCD.^2));

        maeCL(r) = mean(abs(errCL));
        maeCD(r) = mean(abs(errCD));

        coverageCL(r) = mean( ...
            abs(errCL) <= 1.96 * sigmaCL);

        coverageCD(r) = mean( ...
            abs(errCD) <= 1.96 * sigmaCD);

    end

    %% Summary
    fprintf('\nLift coefficient CL:\n');
    fprintf('Mean RMSE: %.6f\n', mean(rmseCL));
    fprintf('RMSE std:  %.6f\n', std(rmseCL));
    fprintf('Mean MAE: %.6f\n', mean(maeCL));
    fprintf('95%% coverage: %.2f%%\n', ...
        100 * mean(coverageCL));

    fprintf('\nDrag coefficient CD:\n');
    fprintf('Mean RMSE: %.6f\n', mean(rmseCD));
    fprintf('RMSE std:  %.6f\n', std(rmseCD));
    fprintf('Mean MAE: %.6f\n', mean(maeCD));
    fprintf('95%% coverage: %.2f%%\n', ...
        100 * mean(coverageCD));

    %% Store results for every split
    vehicleResults = table( ...
        repmat(string(vehicleName), numRepeats, 1), ...
        (1:numRepeats)', ...
        rmseCL, rmseCD, maeCL, maeCD, ...
        coverageCL, coverageCD, ...
        'VariableNames', { ...
        'Vehicle', 'Repeat', ...
        'RMSE_CL', 'RMSE_CD', ...
        'MAE_CL', 'MAE_CD', ...
        'Coverage_CL', 'Coverage_CD'});

    allResults = [allResults; vehicleResults];

end

%% Export reproducible results
outputFile = fullfile(resultsFolder, ...
    'GPR_RepeatedCrossValidation.csv');

writetable(allResults, outputFile);

fprintf('\nResults saved to:\n%s\n', outputFile);
fprintf('\nRepeated GPR evaluation completed.\n');
