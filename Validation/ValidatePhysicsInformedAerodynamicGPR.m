
%% ValidatePhysicsInformedAerodynamicGPR.m
% Validation of physics-informed residual GPR
% for CAV-L and CAV-H aerodynamic coefficients.

clear;
clc;
close all;

fprintf('===== Physics-Informed GPR Validation =====\n');

%% Project paths

validationFolder = fileparts(mfilename('fullpath'));
projectRoot = fileparts(validationFolder);

addpath(genpath(projectRoot));

dataFolder = fullfile(projectRoot, 'Data');

%% Experimental configuration

rng(42, 'twister');

datasets = {
    'CAV-L', 'CAVL_Observations.csv';
    'CAV-H', 'CAVH_Observations.csv'
};

%% Validate each vehicle independently

for k = 1:size(datasets, 1)

    vehicleName = datasets{k, 1};
    filePath = fullfile(dataFolder, datasets{k, 2});

    assert(isfile(filePath), ...
        'Dataset not found: %s', filePath);

    fprintf('\n--- %s ---\n', vehicleName);

    %% Load aerodynamic observations

    T = readtable(filePath);

    requiredColumns = {'Mach', 'AlphaDeg', 'CL', 'CD'};

    assert(all(ismember(requiredColumns, ...
        T.Properties.VariableNames)), ...
        'Dataset column names are incorrect.');

    Mach = T.Mach(:);
    alphaDeg = T.AlphaDeg(:);
    CL = T.CL(:);
    CD = T.CD(:);

    n = numel(Mach);

    assert(n >= 10, ...
        'Insufficient aerodynamic observations.');

    assert(all(isfinite([Mach, alphaDeg, CL, CD]), 'all'), ...
        'Dataset contains invalid values.');

    %% Reproducible 70/30 split

    indices = randperm(n);
    nTrain = floor(0.70 * n);

    trainIdx = indices(1:nTrain);
    testIdx = indices(nTrain+1:end);

    fprintf('Total observations: %d\n', n);
    fprintf('Training observations: %d\n', numel(trainIdx));
    fprintf('Testing observations: %d\n', numel(testIdx));

    %% Initialize model

    model = PhysicsInformedAerodynamicGPR(vehicleName);

    %% Validate published analytical equations

    [CLana, CDana] = model.analyticalModel( ...
        Mach(testIdx), alphaDeg(testIdx));

    assert(all(isfinite(CLana)));
    assert(all(isfinite(CDana)));

    fprintf('Analytical aerodynamic model check PASSED.\n');

    %% Train residual GPR

    model = model.train( ...
        Mach(trainIdx), ...
        alphaDeg(trainIdx), ...
        CL(trainIdx), ...
        CD(trainIdx));

    fprintf('Residual GPR training completed.\n');

    %% Predict on held-out observations

    [CLpred, CDpred, sigmaCL, sigmaCD] = ...
        model.predict(Mach(testIdx), alphaDeg(testIdx));

    %% Prediction errors

    errCL = CLpred - CL(testIdx);
    errCD = CDpred - CD(testIdx);

    rmseCL = sqrt(mean(errCL.^2));
    rmseCD = sqrt(mean(errCD.^2));

    maeCL = mean(abs(errCL));
    maeCD = mean(abs(errCD));

    %% Nominal 95% interval coverage

    coverageCL = mean(abs(errCL) <= 1.96 * sigmaCL);
    coverageCD = mean(abs(errCD) <= 1.96 * sigmaCD);

    %% Display results

    fprintf('\nLift coefficient CL:\n');
    fprintf('RMSE: %.6f\n', rmseCL);
    fprintf('MAE: %.6f\n', maeCL);
    fprintf('95%% interval coverage: %.2f%%\n', ...
        100 * coverageCL);

    fprintf('\nDrag coefficient CD:\n');
    fprintf('RMSE: %.6f\n', rmseCD);
    fprintf('MAE: %.6f\n', maeCD);
    fprintf('95%% interval coverage: %.2f%%\n', ...
        100 * coverageCD);

    %% Numerical validation

    assert(all(isfinite(CLpred)));
    assert(all(isfinite(CDpred)));

    assert(all(isfinite(sigmaCL)));
    assert(all(isfinite(sigmaCD)));

    assert(all(sigmaCL >= 0));
    assert(all(sigmaCD >= 0));

    fprintf('\n%s physics-informed GPR validation PASSED.\n', ...
        vehicleName);

end

fprintf('\n========================================\n');
fprintf('All physics-informed GPR checks completed.\n');
fprintf('========================================\n');
