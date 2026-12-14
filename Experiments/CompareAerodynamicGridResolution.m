%% CompareAerodynamicGridResolution.m
% Compare interpolation fidelity of CAV-L GPR predictions on regular grids.
% Errors are against the trained surrogate, NOT independent physical truth.
clearvars;
clc;

scriptDir = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptDir); % script belongs in Experiments/
addpath(fullfile(projectRoot,'Models'));
resultsDir = fullfile(projectRoot,'Results','AerodynamicDatasets');

S = load(fullfile(resultsDir,'CAVL_GPR_FullDataModel.mat'));
assert(isfield(S,'model') && isa(S.model,'FlexiblePhysicsConstrainedGPR'), ...
    'The MAT file must contain a FlexiblePhysicsConstrainedGPR object named model.');
model = S.model;
assert(model.isTrained,'Loaded model is not trained.');

T = readtable(fullfile(resultsDir,'CAVL_GPR_100x100.csv'));
machBounds = [min(T.Mach),max(T.Mach)];
alphaBounds = [min(T.AlphaDeg),max(T.AlphaDeg)];

% Fixed, reproducible random evaluation points, shared by all grids.
rng(123,'twister');
nRandom = 2000;
Mr = machBounds(1) + diff(machBounds)*rand(nRandom,1);
Ar = alphaBounds(1) + diff(alphaBounds)*rand(nRandom,1);
[CLr,CDr,sCLr,sCDr,sLogCDr] = model.predictRaw(Mr,Ar);

sizes = [25 50 75 100 150];
result = zeros(numel(sizes),13);

for k = 1:numel(sizes)
    n = sizes(k);
    machGrid = linspace(machBounds(1),machBounds(2),n);
    alphaGrid = linspace(alphaBounds(1),alphaBounds(2),n);
    [MG,AG] = meshgrid(machGrid,alphaGrid);

    % Raw GPR outputs are grid-independent. Projection may depend on grid.
    [CL,CD,sCL,sCD,sLogCD] = model.predictRaw(MG,AG);
    [CLprojected,CDprojected] = model.predict(MG,AG);
    maxProjection = max([abs(CLprojected(:)-CL(:));abs(CDprojected(:)-CD(:))]);

    CL = reshape(CL,n,n); CD = reshape(CD,n,n);
    sCL = reshape(sCL,n,n); sCD = reshape(sCD,n,n);
    sLogCD = reshape(sLogCD,n,n);

    % Fixed random points.
    CLi = interp2(machGrid,alphaGrid,CL,Mr,Ar,'linear');
    CDi = interp2(machGrid,alphaGrid,CD,Mr,Ar,'linear');
    sCLi = interp2(machGrid,alphaGrid,sCL,Mr,Ar,'linear');
    sCDi = interp2(machGrid,alphaGrid,sCD,Mr,Ar,'linear');
    sLogCDi = interp2(machGrid,alphaGrid,sLogCD,Mr,Ar,'linear');

    % Deterministic cell centers for a second, more systematic check.
    mc = (machGrid(1:end-1)+machGrid(2:end))/2;
    ac = (alphaGrid(1:end-1)+alphaGrid(2:end))/2;
    [MC,AC] = meshgrid(mc,ac);
    [CLc,CDc] = model.predictRaw(MC,AC);
    CLci = interp2(machGrid,alphaGrid,CL,MC,AC,'linear');
    CDci = interp2(machGrid,alphaGrid,CD,MC,AC,'linear');

    errCL = CLr-CLi; errCD = CDr-CDi;
    errSCL = sCLr-sCLi; errSCD = sCDr-sCDi;
    errSLog = sLogCDr-sLogCDi;
    assert(all(isfinite([errCL;errCD;errSCL;errSCD;errSLog])) && ...
           all(isfinite(CLci(:))) && all(isfinite(CDci(:))), ...
           'Nonfinite interpolation result.');

    result(k,:) = [n,n*n, ...
        sqrt(mean(errCL.^2)),sqrt(mean(errCD.^2)), ...
        max(abs(errCL)),max(abs(errCD)), ...
        sqrt(mean(errSCL.^2)),sqrt(mean(errSCD.^2)), ...
        sqrt(mean(errSLog.^2)), ...
        max(abs(CLc(:)-CLci(:))),max(abs(CDc(:)-CDci(:))), ...
        maxProjection,(n-1)^2];
end

comparison = array2table(result,'VariableNames',{ ...
    'GridSize','Records','CL_RMSE','CD_RMSE', ...
    'CL_MaxRandom','CD_MaxRandom', ...
    'SigmaCL_RMSE','SigmaCD_RMSE','SigmaLogCD_RMSE', ...
    'CL_MaxCellCenter','CD_MaxCellCenter', ...
    'MaxProjectionAdjustment','CellCenterTests'});

fprintf('\n===== CAV-L Grid Resolution Comparison =====\n');
disp(comparison);
fprintf('Random evaluation points per grid: %d\n',nRandom);
fprintf('Cell-center tests vary by grid resolution.\n');
fprintf('Errors measure interpolation relative to direct GPR predictions.\n');

outFile = fullfile(resultsDir,'CAVL_GridResolutionComparison.csv');
writetable(comparison,outFile);
fprintf('Saved comparison: %s\n',outFile);
