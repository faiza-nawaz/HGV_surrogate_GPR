%% CompareAllAerodynamicModels.m
% Unified performance and physics-consistency comparison on identical
% 30 repeated stratified holdout splits.
%
% Models evaluated:
%   1. Duan Analytical       (fixed analytical equations [5])
%   2. Poly2 (Xu2024 Class)  (2D quadratic polynomial fitted per split [22])
%   3. Conventional GPR      (AerodynamicGPRBaseline, no prior)
%   4. Adapted Ma DFS        (Ma2025DFSSurrogate, single-fidelity adaptation [6])
%   5. Unconstrained GPR     (PhysicsInformedAerodynamicGPR)
%   6. Mach-Only Constrained (PhysicsConstrainedAerodynamicGPR)
%   7. Proposed Flexible GPR (FlexiblePhysicsConstrainedGPR: predictRaw for
%                             RMSE, gridwise predict for physics checks)

clear; clc; close all;

%% 1. Project paths
scriptFolder = fileparts(mfilename('fullpath'));
projectRoot  = fileparts(scriptFolder);
addpath(fullfile(projectRoot, 'Models'));

dataFolder    = fullfile(projectRoot, 'Data');
resultsFolder = fullfile(projectRoot, 'Results');
if ~exist(resultsFolder, 'dir'), mkdir(resultsFolder); end

%% 2. Experiment settings
numSplits     = 30;
trainFraction = 0.70;
baseSeed      = 42;
gridSize      = 50;
tol           = 1e-8;

% 'floor' preserves exact splits from RepeatedThreeModelValidation.m (Table I).
% 'round' gives 15/6 (~71/29) for CAV-H instead of 12/9 (~57/43).
splitMode = 'floor';

vehicles  = {'CAV-L', 'CAV-H'};
dataFiles = {'CAVL_Observations.csv', 'CAVH_Observations.csv'};

methodNames = { ...
    'Duan Analytical', ...
    'Poly2 (Xu2024 Class)', ...
    'Conventional GPR', ...
    'Adapted Ma DFS', ...
    'Unconstrained GPR', ...
    'Mach-Only Constrained', ...
    'Proposed Flexible GPR'};

nMethods = numel(methodNames);
records  = cell(0, 12);

%% 3. Run unified evaluation
for v = 1:numel(vehicles)
    vehicle = vehicles{v};
    T = readtable(fullfile(dataFolder, dataFiles{v}));

    M     = T.Mach(:);
    alpha = T.AlphaDeg(:);
    CL    = T.CL(:);
    CD    = T.CD(:);

    machGrid  = linspace(min(M), max(M), gridSize);
    alphaGrid = linspace(min(alpha), max(alpha), gridSize);
    [MG, AG]  = meshgrid(machGrid, alphaGrid);

    alphaGroups = unique(alpha);

    fprintf('\n====================================================\n');
    fprintf('%s: UNIFIED 7-MODEL COMPARISON (splitMode=%s)\n', vehicle, splitMode);
    fprintf('====================================================\n');

    for s = 1:numSplits
        rng(baseSeed + s - 1);

        %% Stratified split (identical order to RepeatedThreeModelValidation.m)
        trainIdx = false(size(M));
        testIdx  = false(size(M));

        for a = 1:numel(alphaGroups)
            idx = find(alpha == alphaGroups(a));
            idx = idx(randperm(numel(idx)));
            nG  = numel(idx);

            if nG == 1
                nTrainG = 1;
            else
                if strcmp(splitMode, 'floor')
                    nTrainG = max(1, min(nG - 1, floor(trainFraction * nG)));
                else
                    nTrainG = max(1, min(nG - 1, round(trainFraction * nG)));
                end
            end

            trainIdx(idx(1:nTrainG)) = true;
            if nTrainG < nG
                testIdx(idx(nTrainG+1:end)) = true;
            end
        end

        Mtrain  = M(trainIdx);     Atrain  = alpha(trainIdx);
        CLtrain = CL(trainIdx);    CDtrain = CD(trainIdx);

        Mtest   = M(testIdx);      Atest   = alpha(testIdx);
        CLtest  = CL(testIdx);     CDtest  = CD(testIdx);

        %% Train models on training split
        % 2. Poly2 (standardized 2D quadratic polynomial)
        muM = mean(Mtrain); sdM = max(std(Mtrain), 1e-8);
        muA = mean(Atrain); sdA = max(std(Atrain), 1e-8);
        XtrPoly = polyDesign(Mtrain, Atrain, muM, sdM, muA, sdA);
        betaCL  = XtrPoly \ CLtrain;
        betaCD  = XtrPoly \ CDtrain;

        % 3. Conventional GPR
        mGPR = AerodynamicGPRBaseline();
        mGPR.train(Mtrain, Atrain, CLtrain, CDtrain);

        % 4. Adapted Ma DFS
        mDFS = Ma2025DFSSurrogate();
        mDFS.train(Mtrain, Atrain, CLtrain, CDtrain);

        % 5. Unconstrained Residual GPR
        mUnc = PhysicsInformedAerodynamicGPR(vehicle);
        mUnc.train(Mtrain, Atrain, CLtrain, CDtrain);

        % 6. Mach-Only Constrained GPR
        mMach = PhysicsConstrainedAerodynamicGPR(vehicle);
        mMach.train(Mtrain, Atrain, CLtrain, CDtrain);

        % 7. Proposed Flexible Constrained GPR
        mFlex = FlexiblePhysicsConstrainedGPR(vehicle);
        mFlex.train(Mtrain, Atrain, CLtrain, CDtrain);

        %% Held-out test predictions
        [CL1, CD1] = mFlex.analyticalModel(Mtest, Atest);

        XtePoly = polyDesign(Mtest, Atest, muM, sdM, muA, sdA);
        CL2 = XtePoly * betaCL;
        CD2 = XtePoly * betaCD;

        [CL3, CD3] = mGPR.predict(Mtest, Atest);
        [CL4, CD4] = mDFS.predict(Mtest, Atest);
        [CL5, CD5] = mUnc.predict(Mtest, Atest);
        [CL6, CD6] = mMach.predict(Mtest, Atest);
        [CL7, CD7] = mFlex.predictRaw(Mtest, Atest); % raw for RMSE

        predTestCL = {CL1, CL2, CL3, CL4, CL5, CL6, CL7};
        predTestCD = {CD1, CD2, CD3, CD4, CD5, CD6, CD7};

        %% 50x50 Grid predictions for physics constraint diagnostics
        [CLg1, CDg1] = mFlex.analyticalModel(MG(:), AG(:));

        XgPoly = polyDesign(MG(:), AG(:), muM, sdM, muA, sdA);
        CLg2 = XgPoly * betaCL;
        CDg2 = XgPoly * betaCD;

        [CLg3, CDg3] = mGPR.predict(MG(:), AG(:));
        [CLg4, CDg4] = mDFS.predict(MG(:), AG(:));
        [CLg5, CDg5] = mUnc.predict(MG(:), AG(:));
        [CLg6, CDg6] = mMach.predict(MG(:), AG(:));
        [CLg7, CDg7] = mFlex.predict(MG(:), AG(:)); % projected on grid

        predGridCL = {CLg1, CLg2, CLg3, CLg4, CLg5, CLg6, CLg7};
        predGridCD = {CDg1, CDg2, CDg3, CDg4, CDg5, CDg6, CDg7};

        %% Compute metrics for all 7 models
        for m = 1:nMethods
            pCL = predTestCL{m}(:);
            pCD = predTestCD{m}(:);

            rmseCL = sqrt(mean((pCL - CLtest).^2));
            rmseCD = sqrt(mean((pCD - CDtest).^2));
            maeCL  = mean(abs(pCL - CLtest));
            maeCD  = mean(abs(pCD - CDtest));

            CLg = reshape(predGridCL{m}, size(MG));
            CDg = reshape(predGridCD{m}, size(MG));

            negDrag   = sum(CDg(:) <= 0);
            liftViol  = sum(diff(CLg, 1, 1) < -tol, 'all');
            dragViol  = sum(diff(CDg, 1, 1) < -tol, 'all');

            records(end+1, :) = { ...
                vehicle, s, methodNames{m}, ...
                numel(trainIdx), numel(testIdx), ...
                rmseCL, rmseCD, maeCL, maeCD, ...
                negDrag, liftViol, dragViol}; %#ok<SAGROW>
        end
    end
end

%% 4. Save detailed results
detailTable = cell2table(records, 'VariableNames', { ...
    'Vehicle', 'Split', 'Method', 'NTrain', 'NTest', ...
    'RMSE_CL', 'RMSE_CD', 'MAE_CL', 'MAE_CD', ...
    'NegativeDrag', 'LiftViolations', 'DragViolations'});

detailFile = fullfile(resultsFolder, 'AllModels_Comparison_Detailed.csv');
writetable(detailTable, detailFile);

%% 5. Summary statistics
summaryRows = cell(0, 12);
for v = 1:numel(vehicles)
    for m = 1:nMethods
        idx = strcmp(detailTable.Vehicle, vehicles{v}) & ...
              strcmp(detailTable.Method, methodNames{m});
        sub = detailTable(idx, :);

        summaryRows(end+1, :) = { ...
            vehicles{v}, methodNames{m}, ...
            mean(sub.RMSE_CL), std(sub.RMSE_CL), median(sub.RMSE_CL), ...
            mean(sub.RMSE_CD), std(sub.RMSE_CD), median(sub.RMSE_CD), ...
            mean(sub.MAE_CL), mean(sub.MAE_CD), ...
            mean(sub.NegativeDrag), ...
            mean(sub.LiftViolations) + mean(sub.DragViolations)}; %#ok<SAGROW>
    end
end

summaryTable = cell2table(summaryRows, 'VariableNames', { ...
    'Vehicle', 'Method', ...
    'MeanRMSE_CL', 'StdRMSE_CL', 'MedianRMSE_CL', ...
    'MeanRMSE_CD', 'StdRMSE_CD', 'MedianRMSE_CD', ...
    'MeanMAE_CL', 'MeanMAE_CD', ...
    'MeanNegativeDrag', 'MeanMonotonicityViolations'});

summaryFile = fullfile(resultsFolder, 'AllModels_Comparison_Summary.csv');
writetable(summaryTable, summaryFile);

fprintf('\n====================================================\n');
fprintf(' UNIFIED 7-MODEL COMPARISON SUMMARY\n');
fprintf('====================================================\n');
disp(summaryTable);
fprintf('Saved:\n  %s\n  %s\n', detailFile, summaryFile);

%% Helper: Standardized 2D quadratic polynomial design matrix
function X = polyDesign(M, A, muM, sdM, muA, sdA)
    Ms = (M(:) - muM) ./ sdM;
    As = (A(:) - muA) ./ sdA;
    X  = [ones(numel(Ms), 1), Ms, As, Ms .* As, Ms.^2, As.^2];
end