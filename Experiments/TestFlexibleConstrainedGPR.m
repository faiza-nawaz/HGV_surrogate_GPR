
clear;
clc;
close all;

%% Project paths
projectRoot = fileparts(fileparts(mfilename('fullpath')));

addpath(fullfile(projectRoot,'Models'));

dataFile = fullfile(projectRoot, ...
    'Data','CAVL_Observations.csv');

%% Load observations
data = readtable(dataFile);

M = data.Mach;
alpha = data.AlphaDeg;
CL = data.CL;
CD = data.CD;

%% Train model
rng(42);

model = FlexiblePhysicsConstrainedGPR('CAV-L');

fprintf('Training flexible constrained GPR...\n');

model.train(M,alpha,CL,CD);

fprintf('Training completed.\n');

%% Prediction grid
machGrid = linspace(min(M),max(M),60);
alphaGrid = linspace(min(alpha),max(alpha),60);

[MG,AG] = meshgrid(machGrid,alphaGrid);

%% Predict
[CLpred,CDpred,sigmaCL,sigmaCD] = ...
    model.predict(MG,AG);

%% Validate constraints
tol = 1e-8;

negativeDrag = sum(CDpred(:) <= 0);

liftViolations = sum( ...
    diff(CLpred,1,1) < -tol,'all');

dragViolations = sum( ...
    diff(CDpred,1,1) < -tol,'all');

fprintf('\n===== Flexible Constrained GPR =====\n');

fprintf('Negative drag: %d\n',negativeDrag);
fprintf('Lift monotonicity violations: %d\n', ...
    liftViolations);
fprintf('Drag monotonicity violations: %d\n', ...
    dragViolations);

fprintf('Minimum predicted CD: %.6f\n', ...
    min(CDpred(:)));

fprintf('All predictions finite: %d\n', ...
    all(isfinite(CLpred(:))) && ...
    all(isfinite(CDpred(:))));

%% Plot surfaces
figure('Color','w','Position',[100 100 1100 450]);

subplot(1,2,1);
surf(MG,AG,CLpred,'EdgeColor','none');
xlabel('Mach');
ylabel('Angle of Attack (deg)');
zlabel('C_L');
title('Flexible Constrained GPR - Lift');
colorbar;
view(40,25);
grid on;

subplot(1,2,2);
surf(MG,AG,CDpred,'EdgeColor','none');
xlabel('Mach');
ylabel('Angle of Attack (deg)');
zlabel('C_D');
title('Flexible Constrained GPR - Drag');
colorbar;
view(40,25);
grid on;


[CLraw, CDraw, sigmaCLraw, sigmaCDraw, sigmaLogCD] = ...
    model.predictRaw(MG, AG);

fprintf('\n===== Raw vs Projected GPR =====\n');

fprintf('Maximum CL adjustment: %.10f\n', ...
    max(abs(CLpred(:) - CLraw(:))));

fprintf('Maximum CD adjustment: %.10f\n', ...
    max(abs(CDpred(:) - CDraw(:))));

fprintf('Raw lift monotonicity violations: %d\n', ...
    sum(diff(CLraw,1,1) < -1e-8,'all'));

fprintf('Raw drag monotonicity violations: %d\n', ...
    sum(diff(CDraw,1,1) < -1e-8,'all'));

fprintf('All raw predictions finite: %d\n', ...
    all(isfinite(CLraw(:))) && ...
    all(isfinite(CDraw(:))));

fprintf('All nominal uncertainties finite: %d\n', ...
    all(isfinite(sigmaCLraw(:))) && ...
    all(isfinite(sigmaCDraw(:))) && ...
    all(isfinite(sigmaLogCD(:))));