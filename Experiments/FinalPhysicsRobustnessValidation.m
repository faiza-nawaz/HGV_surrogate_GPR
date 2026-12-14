
%% FinalPhysicsRobustnessValidation.m
% Experiment 7: Final physics and robustness validation
%
% Evaluates:
% 1. Raw aerodynamic constraint violations
% 2. Gridwise monotonic projection
% 3. Projection adjustment magnitude
% 4. Sensitivity to small training-data perturbations
% 5. Clean vs perturbed prediction accuracy
%
% Vehicles: CAV-L and CAV-H
% Repeated splits: 30
%
% IMPORTANT:
% - Flexible model constraints are gridwise, not global.
% - Held-out RMSE is evaluated on raw predictions.
% - Analytical prior was fitted to underlying observations.
% - This is internal validation, not independent validation.

clear;
clc;
close all;

%% 1. Project paths

projectRoot = fileparts(fileparts(mfilename('fullpath')));

addpath(fullfile(projectRoot,'Models'));

dataFolder = fullfile(projectRoot,'Data');
resultsFolder = fullfile(projectRoot,'Results');

if ~exist(resultsFolder,'dir')
    mkdir(resultsFolder);
end

%% 2. Settings

vehicles = {'CAV-L','CAV-H'};

dataFiles = { ...
    'CAVL_Observations.csv', ...
    'CAVH_Observations.csv'};

numSplits = 30;
baseSeed = 42;

trainFraction = 0.70;

gridSize = 50;

% Relative perturbation levels.
% Values are fractions of the training coefficient
% standard deviation, not percentages of each value.

noiseLevels = [0,0.01,0.03,0.05];

% Small tolerance for numerical comparisons.
tol = 1e-10;

physicsRows = cell(0,12);
robustnessRows = cell(0,7);

%% 3. Loop over vehicles

for v = 1:numel(vehicles)

    vehicle = vehicles{v};

    T = readtable(fullfile(dataFolder,dataFiles{v}));

    M = T.Mach(:);
    alpha = T.AlphaDeg(:);
    CL = T.CL(:);
    CD = T.CD(:);

    n = numel(M);

    fprintf('\n====================================\n');
    fprintf('%s: FINAL PHYSICS AND ROBUSTNESS\n',vehicle);
    fprintf('====================================\n');

    % Fixed evaluation grid.
    machGrid = linspace(min(M),max(M),gridSize);
    alphaGrid = linspace(min(alpha),max(alpha),gridSize);

    [MG,AG] = meshgrid(machGrid,alphaGrid);

    Mquery = MG(:);
    Aquery = AG(:);

    %% 4. Repeated splits

    for s = 1:numSplits

        rng(baseSeed+s-1);

        idx = randperm(n);

        nTrain = floor(trainFraction*n);

        trainIdx = idx(1:nTrain);
        testIdx = idx(nTrain+1:end);

        Mtrain = M(trainIdx);
        Atrain = alpha(trainIdx);
        CLtrain = CL(trainIdx);
        CDtrain = CD(trainIdx);

        Mtest = M(testIdx);
        Atest = alpha(testIdx);
        CLtest = CL(testIdx);
        CDtest = CD(testIdx);

        %% 5. Train clean flexible GPR

        model = FlexiblePhysicsConstrainedGPR(vehicle);

        model.train( ...
            Mtrain,Atrain,CLtrain,CDtrain);

        %% 6. Raw predictions on evaluation grid

        [CL0,CD0] = model.analyticalModel( ...
            Mquery,Aquery);

        rCL = predict( ...
            model.gpCL,[Mquery,Aquery]);

        zCD = predict( ...
            model.gpCD,[Mquery,Aquery]);

        CLraw = CL0+rCL;
        CDraw = CD0.*exp(zCD);

        CLrawGrid = reshape(CLraw,size(MG));
        CDrawGrid = reshape(CDraw,size(MG));

        %% 7. Projected predictions on grid

        [CLprojected,CDprojected] = ...
            model.predict(Mquery,Aquery);

        CLprojectedGrid = reshape( ...
            CLprojected,size(MG));

        CDprojectedGrid = reshape( ...
            CDprojected,size(MG));

        %% 8. Constraint violations
        %
        % Rows correspond to increasing alpha.
        % Columns correspond to increasing Mach.
        %
        % diff(...,1,1) evaluates alpha monotonicity.

        rawLiftDiff = diff(CLrawGrid,1,1);
        rawDragDiff = diff(CDrawGrid,1,1);

        projectedLiftDiff = ...
            diff(CLprojectedGrid,1,1);

        projectedDragDiff = ...
            diff(CDprojectedGrid,1,1);

        rawLiftViolations = sum( ...
            rawLiftDiff(:) < -tol);

        rawDragViolations = sum( ...
            rawDragDiff(:) < -tol);

        projectedLiftViolations = sum( ...
            projectedLiftDiff(:) < -tol);

        projectedDragViolations = sum( ...
            projectedDragDiff(:) < -tol);

        rawNegativeDrag = sum(CDraw(:) <= 0);

        projectedNegativeDrag = sum( ...
            CDprojected(:) <= 0);

        %% 9. Projection adjustment magnitude

        liftAdjustment = ...
            abs(CLprojected(:)-CLraw(:));

        dragAdjustment = ...
            abs(CDprojected(:)-CDraw(:));

        maxLiftAdjustment = max(liftAdjustment);
        maxDragAdjustment = max(dragAdjustment);

        meanLiftAdjustment = mean(liftAdjustment);
        meanDragAdjustment = mean(dragAdjustment);

        physicsRows(end+1,:) = { ...
            vehicle, ...
            s, ...
            rawLiftViolations, ...
            rawDragViolations, ...
            projectedLiftViolations, ...
            projectedDragViolations, ...
            rawNegativeDrag, ...
            projectedNegativeDrag, ...
            maxLiftAdjustment, ...
            maxDragAdjustment, ...
            meanLiftAdjustment, ...
            meanDragAdjustment};

        %% 10. Clean held-out predictions
        %
        % Evaluate raw model to avoid query-set
        % dependence from gridwise projection.

        [CL0test,CD0test] = ...
            model.analyticalModel(Mtest,Atest);

        rCLtest = predict( ...
            model.gpCL,[Mtest,Atest]);

        zCDtest = predict( ...
            model.gpCD,[Mtest,Atest]);

        CLclean = CL0test+rCLtest;
        CDclean = CD0test.*exp(zCDtest);

        %% 11. Training-data perturbation study

        for k = 1:numel(noiseLevels)

            noiseLevel = noiseLevels(k);

            % Independent perturbations to the
            % aerodynamic coefficient observations.

            rng(baseSeed+10000*v+100*s+k);

            sigmaNoiseCL = ...
                noiseLevel*std(CLtrain);

            sigmaNoiseCD = ...
                noiseLevel*std(CDtrain);

            CLperturbed = CLtrain + ...
                sigmaNoiseCL*randn(size(CLtrain));

            CDperturbed = CDtrain + ...
                sigmaNoiseCD*randn(size(CDtrain));

            % Ensure positive drag observations.
            CDperturbed = max(CDperturbed,1e-8);

            perturbedModel = ...
                FlexiblePhysicsConstrainedGPR(vehicle);

            perturbedModel.train( ...
                Mtrain,Atrain, ...
                CLperturbed,CDperturbed);

            %% 12. Raw perturbed test predictions

            [CL0pert,CD0pert] = ...
                perturbedModel.analyticalModel( ...
                    Mtest,Atest);

            rCLpert = predict( ...
                perturbedModel.gpCL, ...
                [Mtest,Atest]);

            zCDpert = predict( ...
                perturbedModel.gpCD, ...
                [Mtest,Atest]);

            CLprediction = CL0pert+rCLpert;

            CDprediction = CD0pert.*exp(zCDpert);

            %% 13. Accuracy and sensitivity

            rmseCL = sqrt(mean( ...
                (CLprediction-CLtest).^2));

            rmseCD = sqrt(mean( ...
                (CDprediction-CDtest).^2));

            sensitivityCL = sqrt(mean( ...
                (CLprediction-CLclean).^2));

            sensitivityCD = sqrt(mean( ...
                (CDprediction-CDclean).^2));

            robustnessRows(end+1,:) = { ...
                vehicle, ...
                s, ...
                noiseLevel, ...
                rmseCL, ...
                rmseCD, ...
                sensitivityCL, ...
                sensitivityCD};

        end

        fprintf('Split %2d/%d completed.\n', ...
            s,numSplits);

    end

end

%% 14. Save detailed results

physicsTable = cell2table(physicsRows, ...
    'VariableNames',{ ...
    'Vehicle', ...
    'Split', ...
    'RawLiftViolations', ...
    'RawDragViolations', ...
    'ProjectedLiftViolations', ...
    'ProjectedDragViolations', ...
    'RawNegativeDrag', ...
    'ProjectedNegativeDrag', ...
    'MaxLiftAdjustment', ...
    'MaxDragAdjustment', ...
    'MeanLiftAdjustment', ...
    'MeanDragAdjustment'});

robustnessTable = cell2table(robustnessRows, ...
    'VariableNames',{ ...
    'Vehicle', ...
    'Split', ...
    'NoiseLevel', ...
    'RMSE_CL', ...
    'RMSE_CD', ...
    'Sensitivity_CL', ...
    'Sensitivity_CD'});

physicsFile = fullfile(resultsFolder, ...
    'FinalPhysics_Detailed.csv');

robustnessFile = fullfile(resultsFolder, ...
    'FinalRobustness_Detailed.csv');

writetable(physicsTable,physicsFile);
writetable(robustnessTable,robustnessFile);

%% 15. Physics summary

physicsSummaryRows = cell(0,11);

for v = 1:numel(vehicles)

    idx = strcmp(physicsTable.Vehicle,vehicles{v});

    subset = physicsTable(idx,:);

    physicsSummaryRows(end+1,:) = { ...
        vehicles{v}, ...
        mean(subset.RawLiftViolations), ...
        mean(subset.RawDragViolations), ...
        mean(subset.ProjectedLiftViolations), ...
        mean(subset.ProjectedDragViolations), ...
        mean(subset.RawNegativeDrag), ...
        mean(subset.ProjectedNegativeDrag), ...
        max(subset.MaxLiftAdjustment), ...
        max(subset.MaxDragAdjustment), ...
        mean(subset.MeanLiftAdjustment), ...
        mean(subset.MeanDragAdjustment)};

end

physicsSummary = cell2table(physicsSummaryRows, ...
    'VariableNames',{ ...
    'Vehicle', ...
    'MeanRawLiftViolations', ...
    'MeanRawDragViolations', ...
    'MeanProjectedLiftViolations', ...
    'MeanProjectedDragViolations', ...
    'MeanRawNegativeDrag', ...
    'MeanProjectedNegativeDrag', ...
    'MaxLiftAdjustment', ...
    'MaxDragAdjustment', ...
    'MeanLiftAdjustment', ...
    'MeanDragAdjustment'});

physicsSummaryFile = fullfile(resultsFolder, ...
    'FinalPhysics_Summary.csv');

writetable(physicsSummary,physicsSummaryFile);

%% 16. Robustness summary

robustnessSummaryRows = cell(0,7);

for v = 1:numel(vehicles)

    for k = 1:numel(noiseLevels)

        level = noiseLevels(k);

        idx = ...
            strcmp(robustnessTable.Vehicle,vehicles{v}) & ...
            abs(robustnessTable.NoiseLevel-level)<1e-12;

        subset = robustnessTable(idx,:);

        robustnessSummaryRows(end+1,:) = { ...
            vehicles{v}, ...
            level, ...
            mean(subset.RMSE_CL), ...
            mean(subset.RMSE_CD), ...
            std(subset.RMSE_CL), ...
            std(subset.RMSE_CD), ...
            mean(subset.Sensitivity_CL + ...
                 subset.Sensitivity_CD)};

    end

end

robustnessSummary = cell2table( ...
    robustnessSummaryRows, ...
    'VariableNames',{ ...
    'Vehicle', ...
    'NoiseLevel', ...
    'MeanRMSE_CL', ...
    'MeanRMSE_CD', ...
    'StdRMSE_CL', ...
    'StdRMSE_CD', ...
    'MeanCombinedSensitivity'});

robustnessSummaryFile = fullfile(resultsFolder, ...
    'FinalRobustness_Summary.csv');

writetable(robustnessSummary,robustnessSummaryFile);

%% 17. Display results

fprintf('\n====================================\n');
fprintf('FINAL PHYSICS VALIDATION\n');
fprintf('====================================\n');

disp(physicsSummary);

fprintf('\n====================================\n');
fprintf('FINAL ROBUSTNESS VALIDATION\n');
fprintf('====================================\n');

disp(robustnessSummary);

fprintf('\nResults saved successfully.\n');
fprintf('Physics summary:\n%s\n',physicsSummaryFile);
fprintf('Robustness summary:\n%s\n',robustnessSummaryFile);
