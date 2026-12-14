%% GenerateCAVHAerodynamicDataset.m
% Stage 1 verification dataset: CAV-H, 100 x 100 supported-domain grid.
% These rows are model-generated predictions, not new observations.
% Run this script from any folder; its location must be under the project.

clearvars;
clc;

scriptDir = fileparts(mfilename('fullpath'));
% Place this script in the project's Experiments folder.
projectRoot = fileparts(scriptDir);
addpath(fullfile(projectRoot,'Models'));

vehicle = 'CAV-H';
dataPath = fullfile(projectRoot,'Data','CAVH_Observations.csv');
outputDir = fullfile(projectRoot,'Results','AerodynamicDatasets');
if ~exist(outputDir,'dir')
    mkdir(outputDir);
end

%% 1. Load and verify the original observations
obs = readtable(dataPath);
required = {'Mach','AlphaDeg','CL','CD'};
assert(all(ismember(required,obs.Properties.VariableNames)), ...
    'Observation CSV must contain Mach, AlphaDeg, CL, CD.');
assert(height(obs)>=5,'Too few CAV-H observations for training.');
assert(all(isfinite(obs{:,required}),'all'), ...
    'Observation table contains nonfinite values.');
assert(all(obs.Mach>0) && all(obs.AlphaDeg>=0) && all(obs.CD>0), ...
    'Invalid observation values.');

%% 2. Train the deployment model on all available observations
seed = 42;
rng(seed,'twister');
model = FlexiblePhysicsConstrainedGPR(vehicle);
model.train(obs.Mach,obs.AlphaDeg,obs.CL,obs.CD);

%% 3. Generate a regular reference grid inside observed bounds
nMach = 100;
nAlpha = 100;
machAxis = linspace(min(obs.Mach),max(obs.Mach),nMach);
alphaAxis = linspace(min(obs.AlphaDeg),max(obs.AlphaDeg),nAlpha);
[MG,AG] = meshgrid(machAxis,alphaAxis);

%% 4. Evaluate analytical, raw GPR, and projected GPR outputs
[CLanalytical,CDanalytical] = model.analyticalModel(MG,AG);
[CLraw,CDraw,sigmaCL,sigmaCD,sigmaLogCD] = model.predictRaw(MG,AG);
[CLfinal,CDfinal] = model.predict(MG,AG);

%% 5. Validate predictions and constraint diagnostics
tol = 1e-8;
assert(all(isfinite([CLanalytical(:);CDanalytical(:);CLraw(:); ...
    CDraw(:);CLfinal(:);CDfinal(:);sigmaCL(:); ...
    sigmaCD(:);sigmaLogCD(:)])), 'Nonfinite model outputs.');
assert(all(CDraw(:)>0) && all(CDfinal(:)>0), 'Nonpositive drag.');
assert(all(sigmaCL(:)>=0) && all(sigmaCD(:)>=0) && ...
    all(sigmaLogCD(:)>=0), 'Negative nominal uncertainty.');
assert(all(diff(CLfinal,1,1)>=-tol,'all'), ...
    'Projected lift is not nondecreasing along alpha.');
assert(all(diff(CDfinal,1,1)>=-tol,'all'), ...
    'Projected drag is not nondecreasing along alpha.');

CLadjustment = CLfinal - CLraw;
CDadjustment = CDfinal - CDraw;
projectionApplied = abs(CLadjustment)>tol | abs(CDadjustment)>tol;

%% 6. Build the export table (one row per Mach-angle pair)
n = numel(MG);
vehicleCol = repmat(string(vehicle),n,1);
inTrainingBounds = MG(:)>=min(obs.Mach) & MG(:)<=max(obs.Mach) & ...
    AG(:)>=min(obs.AlphaDeg) & AG(:)<=max(obs.AlphaDeg);

dataset = table(vehicleCol,MG(:),AG(:),inTrainingBounds, ...
    CLanalytical(:),CDanalytical(:),CLraw(:),CDraw(:), ...
    CLfinal(:),CDfinal(:),CLadjustment(:),CDadjustment(:), ...
    projectionApplied(:),sigmaCL(:),sigmaCD(:),sigmaLogCD(:), ...
    'VariableNames',{'Vehicle','Mach','AlphaDeg','InTrainingBounds', ...
    'CL_Analytical','CD_Analytical','CL_GPR_Raw','CD_GPR_Raw', ...
    'CL_Final','CD_Final','CL_Adjustment','CD_Adjustment', ...
    'ProjectionApplied','SigmaCL_Nominal','SigmaCD_Nominal', ...
    'SigmaLogCD_Nominal'});
assert(height(dataset)==nMach*nAlpha,'Unexpected dataset row count.');

%% 7. Metadata and export
metadata = struct();
metadata.description = 'CAV-H surrogate-generated aerodynamic reference grid';
metadata.vehicle = vehicle;
metadata.nOriginalObservations = height(obs);
metadata.nMach = nMach;
metadata.nAlpha = nAlpha;
metadata.machBounds = [min(obs.Mach),max(obs.Mach)];
metadata.alphaBoundsDeg = [min(obs.AlphaDeg),max(obs.AlphaDeg)];
metadata.randomSeed = seed;
metadata.modelClass = class(model);
metadata.trainingMode = 'Full available observation set';
metadata.uncertaintyStatus = 'Nominal, uncalibrated, pre-projection';
metadata.domainNote = ['InTrainingBounds indicates rectangular observed bounds; ' ...
    'it does not imply independently validated interpolation.'];
metadata.gridNote = 'Regular verification grid; not optimized for density';
metadata.matlabVersion = version;
metadata.createdUTC = char(datetime('now','TimeZone','UTC', ...
    'Format','yyyy-MM-dd''T''HH:mm:ssXXX'));

csvPath = fullfile(outputDir,'CAVH_GPR_100x100.csv');
matPath = fullfile(outputDir,'CAVH_GPR_100x100.mat');
modelPath = fullfile(outputDir,'CAVH_GPR_FullDataModel.mat');
writetable(dataset,csvPath);
save(matPath,'dataset','metadata','obs','machAxis','alphaAxis');
save(modelPath,'model','metadata');

fprintf('\n===== CAV-H Aerodynamic Dataset =====\n');
fprintf('Original observations: %d\n',height(obs));
fprintf('Generated predictions: %d\n',height(dataset));
fprintf('Mach range: %.2f to %.2f\n',metadata.machBounds);
fprintf('Alpha range: %.2f to %.2f deg\n',metadata.alphaBoundsDeg);
fprintf('Nonpositive final CD: %d\n',sum(CDfinal(:)<=0));
fprintf('Projected CL monotonicity violations: %d\n', ...
    sum(diff(CLfinal,1,1)<-tol,'all'));
fprintf('Projected CD monotonicity violations: %d\n', ...
    sum(diff(CDfinal,1,1)<-tol,'all'));
fprintf('Projection-adjusted rows: %d\n',sum(projectionApplied(:)));
fprintf('Maximum CL adjustment: %.10g\n',max(abs(CLadjustment(:))));
fprintf('Maximum CD adjustment: %.10g\n',max(abs(CDadjustment(:))));
fprintf('CSV: %s\nMAT: %s\nModel: %s\n', ...
    csvPath,matPath,modelPath);
