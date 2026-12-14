
%% GeneratePredictionFigures.m
% Two-panel aerodynamic surrogate prediction figure
%
% (a) Lift coefficient versus Mach number
% (b) Drag coefficient versus Mach number
%
% Vehicle: CAV-L
% Angle of attack: 15 degrees
%
% Models:
% 1. Duan analytical model
% 2. Conventional GPR
% 3. Proposed physics-informed residual GPR
%
% IMPORTANT:
% The Duan analytical prior was originally fitted using
% the source observations. Consequently, these results
% are illustrative, not an independent generalization test.
%
% The predictive intervals are nominal, not calibrated.

clear;
clc;
close all;

%% 1. Project paths

scriptFolder = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptFolder);

addpath(fullfile(projectRoot, 'Models'));

dataFile = fullfile(projectRoot, ...
    'Data', 'CAVL_Observations.csv');

figureFolder = fullfile(projectRoot, 'Figures');

if ~exist(figureFolder, 'dir')
    mkdir(figureFolder);
end

%% 2. Load aerodynamic observations

T = readtable(dataFile);

Mach = T.Mach(:);
Alpha = T.AlphaDeg(:);
CL = T.CL(:);
CD = T.CD(:);

N = numel(Mach);

assert(all(isfinite([Mach; Alpha; CL; CD])), ...
    'Dataset contains non-finite observations.');

%% 3. Reproducible stratified split

rng(42);

trainIdx = [];
testIdx = [];

alphaLevels = unique(Alpha);

for k = 1:numel(alphaLevels)

    idx = find(Alpha == alphaLevels(k));

    idx = idx(randperm(numel(idx)));

    n = numel(idx);

    assert(n >= 2, ...
        'Each alpha group requires at least two observations.');

    nTrain = max(1, min(n-1, round(0.70*n)));

    trainIdx = [trainIdx; idx(1:nTrain)];
    testIdx = [testIdx; idx(nTrain+1:end)];

end

assert(isempty(intersect(trainIdx,testIdx)), ...
    'Train/test overlap detected.');

assert(numel(unique([trainIdx;testIdx])) == N, ...
    'Incomplete train/test partition.');

%% 4. Train aerodynamic models

baseline = AerodynamicGPRBaseline();

baseline.train( ...
    Mach(trainIdx), Alpha(trainIdx), ...
    CL(trainIdx), CD(trainIdx));

proposed = PhysicsInformedAerodynamicGPR('CAV-L');

proposed.train( ...
    Mach(trainIdx), Alpha(trainIdx), ...
    CL(trainIdx), CD(trainIdx));

%% 5. Prediction grid

alphaPlot = 15;

assert(any(alphaLevels == alphaPlot), ...
    'Selected angle of attack is not in the dataset.');

Mgrid = linspace(min(Mach), max(Mach), 400)';
Agrid = alphaPlot*ones(size(Mgrid));

% Analytical model
[CL_Duan, CD_Duan] = ...
    proposed.analyticalModel(Mgrid,Agrid);

% Conventional GPR
[CL_GPR, CD_GPR, sCL_GPR, sCD_GPR] = ...
    baseline.predict(Mgrid,Agrid);

% Proposed residual GPR
[CL_PI, CD_PI, sCL_PI, sCD_PI] = ...
    proposed.predict(Mgrid,Agrid);

% Convert outputs to columns
CL_Duan = CL_Duan(:);
CD_Duan = CD_Duan(:);

CL_GPR = CL_GPR(:);
CD_GPR = CD_GPR(:);

CL_PI = CL_PI(:);
CD_PI = CD_PI(:);

sCL_GPR = sCL_GPR(:);
sCD_GPR = sCD_GPR(:);

sCL_PI = sCL_PI(:);
sCD_PI = sCD_PI(:);

assert(all(isfinite([ ...
    CL_Duan; CD_Duan; ...
    CL_GPR; CD_GPR; ...
    CL_PI; CD_PI; ...
    sCL_GPR; sCD_GPR; ...
    sCL_PI; sCD_PI])), ...
    'Non-finite predictions detected.');

assert(all([sCL_GPR; sCD_GPR; ...
    sCL_PI; sCD_PI] >= 0), ...
    'Negative uncertainty detected.');

%% 6. Nominal 95% prediction intervals

z = 1.96;

CL_PI_L = CL_PI-z*sCL_PI;
CL_PI_U = CL_PI+z*sCL_PI;

CD_PI_L = CD_PI-z*sCD_PI;
CD_PI_U = CD_PI+z*sCD_PI;

CL_GPR_L = CL_GPR-z*sCL_GPR;
CL_GPR_U = CL_GPR+z*sCL_GPR;

CD_GPR_L = CD_GPR-z*sCD_GPR;
CD_GPR_U = CD_GPR+z*sCD_GPR;

%% 7. Training and testing observations at alphaPlot

trainMask = false(N,1);
testMask = false(N,1);

trainMask(trainIdx) = true;
testMask(testIdx) = true;

trainMask = trainMask & (Alpha == alphaPlot);
testMask = testMask & (Alpha == alphaPlot);

%% 8. Compute metrics using ALL held-out observations
% Metrics use the full test set across all alpha values.
% The plotted curves use alphaPlot only.

Mt = Mach(testIdx);
At = Alpha(testIdx);

CLt = CL(testIdx);
CDt = CD(testIdx);

[CLt_GPR, CDt_GPR, ...
    sCLt_GPR, sCDt_GPR] = baseline.predict(Mt,At);

[CLt_PI, CDt_PI, ...
    sCLt_PI, sCDt_PI] = proposed.predict(Mt,At);

% Ensure consistent vector shapes
CLt_GPR = CLt_GPR(:);
CDt_GPR = CDt_GPR(:);

CLt_PI = CLt_PI(:);
CDt_PI = CDt_PI(:);

sCLt_PI = sCLt_PI(:);
sCDt_PI = sCDt_PI(:);

sCLt_GPR = sCLt_GPR(:);
sCDt_GPR = sCDt_GPR(:);

% RMSE
rmseCL_PI = sqrt(mean((CLt-CLt_PI).^2));
rmseCD_PI = sqrt(mean((CDt-CDt_PI).^2));

rmseCL_GPR = sqrt(mean((CLt-CLt_GPR).^2));
rmseCD_GPR = sqrt(mean((CDt-CDt_GPR).^2));

% Proposed model interval coverage
picpCL = mean( ...
    (CLt >= CLt_PI-z*sCLt_PI) & ...
    (CLt <= CLt_PI+z*sCLt_PI));

picpCD = mean( ...
    (CDt >= CDt_PI-z*sCDt_PI) & ...
    (CDt <= CDt_PI+z*sCDt_PI));

% Mean prediction interval width
mpiwCL = mean(2*z*sCLt_PI);
mpiwCD = mean(2*z*sCDt_PI);

fprintf('\n===== Figure 1 Metrics =====\n');
fprintf('Training samples: %d\n',numel(trainIdx));
fprintf('Testing samples : %d\n',numel(testIdx));

fprintf('\nLift:\n');
fprintf('Proposed RMSE = %.6f\n',rmseCL_PI);
fprintf('GPR RMSE      = %.6f\n',rmseCL_GPR);
fprintf('PICP          = %.2f %%\n',100*picpCL);
fprintf('MPIW          = %.6f\n',mpiwCL);

fprintf('\nDrag:\n');
fprintf('Proposed RMSE = %.6f\n',rmseCD_PI);
fprintf('GPR RMSE      = %.6f\n',rmseCD_GPR);
fprintf('PICP          = %.2f %%\n',100*picpCD);
fprintf('MPIW          = %.6f\n',mpiwCD);

%% 9. Figure formatting

fontName = 'Times New Roman';

blue = [0.05 0.30 0.63];
orange = [0.88 0.38 0.12];
gray = [0.43 0.43 0.43];

blueShade = [0.65 0.79 0.94];
orangeShade = [0.97 0.81 0.69];

fig = figure( ...
    'Color','w', ...
    'Units','inches', ...
    'Position',[1 1 7.4 3.8]);

tl = tiledlayout(1,2, ...
    'TileSpacing','compact', ...
    'Padding','compact');

%% 10. Panel (a): Lift coefficient

ax1 = nexttile;
hold on;

% Conventional GPR uncertainty
hBandGPR = fill( ...
    [Mgrid;flipud(Mgrid)], ...
    [CL_GPR_L;flipud(CL_GPR_U)], ...
    orangeShade, ...
    'EdgeColor','none', ...
    'FaceAlpha',0.23);

% Proposed GPR uncertainty
hBandPI = fill( ...
    [Mgrid;flipud(Mgrid)], ...
    [CL_PI_L;flipud(CL_PI_U)], ...
    blueShade, ...
    'EdgeColor','none', ...
    'FaceAlpha',0.40);

% Model predictions
hDuan = plot(Mgrid,CL_Duan,'--', ...
    'Color',gray,'LineWidth',1.4);

hGPR = plot(Mgrid,CL_GPR,'-.', ...
    'Color',orange,'LineWidth',1.5);

hPI = plot(Mgrid,CL_PI,'-', ...
    'Color',blue,'LineWidth',2.1);

% Observations
hTrain = scatter( ...
    Mach(trainMask),CL(trainMask), ...
    28,'k','filled');

hTest = scatter( ...
    Mach(testMask),CL(testMask), ...
    42,'o', ...
    'MarkerEdgeColor',[0.75 0.05 0.08], ...
    'LineWidth',1.4);

xlabel('Mach number');
ylabel('Lift coefficient, C_L');

title('(a) Lift coefficient prediction', ...
    'FontWeight','normal');

grid on;
box on;

set(gca, ...
    'FontName',fontName, ...
    'FontSize',9, ...
    'LineWidth',0.8, ...
    'Layer','top');

xlim([min(Mgrid) max(Mgrid)]);

% Quantitative annotation
liftText = sprintf([ ...
    'RMSE_{PI} = %.4f\n' ...
    'RMSE_{GPR} = %.4f\n' ...
    'PICP_{95} = %.1f%%\n' ...
    'MPIW_{95} = %.4f'], ...
    rmseCL_PI,rmseCL_GPR, ...
    100*picpCL,mpiwCL);

text(0.97,0.97,liftText, ...
    'Units','normalized', ...
    'HorizontalAlignment','right', ...
    'VerticalAlignment','top', ...
    'FontSize',7.2, ...
    'BackgroundColor','w', ...
    'EdgeColor',[0.80 0.80 0.80], ...
    'Margin',4);

hold off;

%% 11. Panel (b): Drag coefficient

ax2 = nexttile;
hold on;

fill( ...
    [Mgrid;flipud(Mgrid)], ...
    [CD_GPR_L;flipud(CD_GPR_U)], ...
    orangeShade, ...
    'EdgeColor','none', ...
    'FaceAlpha',0.23);

fill( ...
    [Mgrid;flipud(Mgrid)], ...
    [CD_PI_L;flipud(CD_PI_U)], ...
    blueShade, ...
    'EdgeColor','none', ...
    'FaceAlpha',0.40);

plot(Mgrid,CD_Duan,'--', ...
    'Color',gray,'LineWidth',1.4);

plot(Mgrid,CD_GPR,'-.', ...
    'Color',orange,'LineWidth',1.5);

plot(Mgrid,CD_PI,'-', ...
    'Color',blue,'LineWidth',2.1);

scatter( ...
    Mach(trainMask),CD(trainMask), ...
    28,'k','filled');

scatter( ...
    Mach(testMask),CD(testMask), ...
    42,'o', ...
    'MarkerEdgeColor',[0.75 0.05 0.08], ...
    'LineWidth',1.4);

xlabel('Mach number');
ylabel('Drag coefficient, C_D');

title('(b) Drag coefficient prediction', ...
    'FontWeight','normal');

grid on;
box on;

set(gca, ...
    'FontName',fontName, ...
    'FontSize',9, ...
    'LineWidth',0.8, ...
    'Layer','top');

xlim([min(Mgrid) max(Mgrid)]);

dragText = sprintf([ ...
    'RMSE_{PI} = %.4f\n' ...
    'RMSE_{GPR} = %.4f\n' ...
    'PICP_{95} = %.1f%%\n' ...
    'MPIW_{95} = %.4f'], ...
    rmseCD_PI,rmseCD_GPR, ...
    100*picpCD,mpiwCD);

text(0.97,0.97,dragText, ...
    'Units','normalized', ...
    'HorizontalAlignment','right', ...
    'VerticalAlignment','top', ...
    'FontSize',7.2, ...
    'BackgroundColor','w', ...
    'EdgeColor',[0.80 0.80 0.80], ...
    'Margin',4);

hold off;

%% 12. Shared legend

lgd = legend(ax1, ...
    [hDuan,hGPR,hPI, ...
     hBandGPR,hBandPI,hTrain,hTest], ...
    {'Duan analytical', ...
     'Conventional GPR', ...
     'Proposed residual GPR', ...
     'GPR 95% interval', ...
     'Proposed 95% interval', ...
     'Training data', ...
     'Held-out data'}, ...
    'Orientation','horizontal', ...
    'FontSize',7.5, ...
    'NumColumns',4);

lgd.Layout.Tile = 'south';

%% 13. Export publication-quality files

pngFile = fullfile(figureFolder, ...
    'Fig1_CAVL_EnhancedPrediction.png');

pdfFile = fullfile(figureFolder, ...
    'Fig1_CAVL_EnhancedPrediction.pdf');

exportgraphics(fig,pngFile, ...
    'Resolution',600);

exportgraphics(fig,pdfFile, ...
    'ContentType','vector');

fprintf('\nFigure exported successfully.\n');
fprintf('%s\n',pngFile);
fprintf('%s\n',pdfFile);
