
clear;
clc;

%% Project paths
projectRoot = '/MATLAB Drive/HGV_Aerodynamic_Surrogate_Conference';
addpath(fullfile(projectRoot,'Models'));

resultsDir = fullfile(projectRoot, ...
    'Results','AerodynamicDatasets');

%% Load exported dataset
T = readtable(fullfile(resultsDir, ...
    'CAVL_GPR_100x100.csv'));

%% Load trained model
S = load(fullfile(resultsDir, ...
    'CAVL_GPR_FullDataModel.mat'));

disp('Variables stored in model file:');
disp(fieldnames(S));

%% Find trained model
modelFields = fieldnames(S);
model = [];

for k = 1:numel(modelFields)
    value = S.(modelFields{k});

    if isa(value,'FlexiblePhysicsConstrainedGPR')
        model = value;
        break;
    end
end

assert(~isempty(model), ...
    'Trained GPR model not found in MAT file.');

assert(model.isTrained, ...
    'Loaded GPR model is not trained.');

%% Reconstruct grid
machGrid = unique(T.Mach);
alphaGrid = unique(T.AlphaDeg);

nM = numel(machGrid);
nA = numel(alphaGrid);

assert(height(T) == nM*nA, ...
    'Dataset dimensions do not match grid.');

% Sort into consistent grid order
T = sortrows(T,{'Mach','AlphaDeg'});

CLgrid = reshape(T.CL_Final,nA,nM);
CDgrid = reshape(T.CD_Final,nA,nM);

%% Generate independent test points
rng(123);

nTest = 2000;

Mtest = min(machGrid) + ...
    (max(machGrid)-min(machGrid))*rand(nTest,1);

Atest = min(alphaGrid) + ...
    (max(alphaGrid)-min(alphaGrid))*rand(nTest,1);

%% Direct raw GPR predictions
[CLdirect,CDdirect] = model.predictRaw(Mtest,Atest);

%% Bilinear interpolation
CLinterp = interp2(machGrid,alphaGrid, ...
    CLgrid,Mtest,Atest,'linear');

CDinterp = interp2(machGrid,alphaGrid, ...
    CDgrid,Mtest,Atest,'linear');

%% Calculate errors
errorCL = CLdirect-CLinterp;
errorCD = CDdirect-CDinterp;

rmseCL = sqrt(mean(errorCL.^2));
rmseCD = sqrt(mean(errorCD.^2));

maxCL = max(abs(errorCL));
maxCD = max(abs(errorCD));

fprintf('\n===== Aerodynamic Dataset Interpolation =====\n');
fprintf('Grid: %d x %d\n',nM,nA);
fprintf('Test points: %d\n',nTest);

fprintf('CL RMSE: %.10f\n',rmseCL);
fprintf('CD RMSE: %.10f\n',rmseCD);

fprintf('Maximum CL error: %.10f\n',maxCL);
fprintf('Maximum CD error: %.10f\n',maxCD);

fprintf('All interpolated values finite: %d\n', ...
    all(isfinite(CLinterp)) && ...
    all(isfinite(CDinterp)));
