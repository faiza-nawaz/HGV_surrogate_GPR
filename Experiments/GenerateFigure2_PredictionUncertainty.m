
%% GenerateFigure2_PredictionUncertainty.m
% IEEE Conference Paper - Figure 2
% Aerodynamic predictions with nominal uncertainty
%
% Models fitted on all available observations.
% Intervals are nominal, not conformally calibrated.
% This is an illustrative fit, not held-out validation.

clear; clc; close all;

root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'Models'));

dataDir = fullfile(root,'Data');
figDir = fullfile(root,'Figures');

if ~exist(figDir,'dir')
    mkdir(figDir);
end

vehicles = {'CAV-L','CAV-H'};
files = {'CAVL_Observations.csv', ...
         'CAVH_Observations.csv'};

alphaFixed = 15;
nPoints = 200;

% Central nominal 80% Gaussian interval.
z = 1.28155156554460;

fig = figure('Color','w', ...
    'Position',[80 80 1500 1000]);

tiledlayout(2,2, ...
    'TileSpacing','compact', ...
    'Padding','compact');

for v = 1:2

    T = readtable(fullfile(dataDir,files{v}));

    M = T.Mach(:);
    A = T.AlphaDeg(:);
    CL = T.CL(:);
    CD = T.CD(:);

    model = FlexiblePhysicsConstrainedGPR( ...
        vehicles{v});

    model.train(M,A,CL,CD);

    machLine = linspace(min(M),max(M),nPoints)';
    alphaLine = alphaFixed*ones(size(machLine));

    [CL0,CD0] = model.analyticalModel( ...
        machLine,alphaLine);

    [rCL,sigmaCL] = predict( ...
        model.gpCL,[machLine,alphaLine]);

    [zCD,sigmaLogCD] = predict( ...
        model.gpCD,[machLine,alphaLine]);

    CLhat = CL0+rCL;

    logCDhat = log(CD0)+zCD;
    CDhat = exp(logCDhat);

    lowerCL = CLhat-z*sigmaCL;
    upperCL = CLhat+z*sigmaCL;

    lowerCD = exp(logCDhat-z*sigmaLogCD);
    upperCD = exp(logCDhat+z*sigmaLogCD);

    % Display only observations at selected alpha.
    obsIdx = abs(A-alphaFixed)<1e-8;

    %% Lift panel
    nexttile((v-1)*2+1);

    fill([machLine;flipud(machLine)], ...
         [lowerCL;flipud(upperCL)], ...
         [0.65 0.82 1], ...
         'FaceAlpha',0.5, ...
         'EdgeColor','none');

    hold on;

    plot(machLine,CL0,'k--', ...
        'LineWidth',1.7);

    plot(machLine,CLhat, ...
        'Color',[0 0.35 0.85], ...
        'LineWidth',2.5);

    scatter(M(obsIdx),CL(obsIdx),75, ...
        'r','filled', ...
        'MarkerEdgeColor','k');

    xlabel('Mach number');
    ylabel('Lift coefficient C_L');

    title(sprintf('%s: Lift Prediction', ...
        vehicles{v}), ...
        'FontWeight','bold');

    legend('Nominal 80% interval', ...
           'Analytical prior', ...
           'Flexible GPR', ...
           'Observations', ...
           'Location','best');

    grid on; box on;
    set(gca,'FontSize',11);

    %% Drag panel
    nexttile((v-1)*2+2);

    fill([machLine;flipud(machLine)], ...
         [lowerCD;flipud(upperCD)], ...
         [1 0.78 0.65], ...
         'FaceAlpha',0.5, ...
         'EdgeColor','none');

    hold on;

    plot(machLine,CD0,'k--', ...
        'LineWidth',1.7);

    plot(machLine,CDhat, ...
        'Color',[0.85 0.20 0.05], ...
        'LineWidth',2.5);

    scatter(M(obsIdx),CD(obsIdx),75, ...
        'r','filled', ...
        'MarkerEdgeColor','k');

    xlabel('Mach number');
    ylabel('Drag coefficient C_D');

    title(sprintf('%s: Drag Prediction', ...
        vehicles{v}), ...
        'FontWeight','bold');

    legend('Nominal 80% interval', ...
           'Analytical prior', ...
           'Flexible GPR', ...
           'Observations', ...
           'Location','best');

    grid on; box on;
    set(gca,'FontSize',11);

end

sgtitle(sprintf( ...
    'Aerodynamic Predictions and Nominal Uncertainty at alpha = %g deg', ...
    alphaFixed), ...
    'FontWeight','bold', ...
    'FontSize',16);

pngFile = fullfile(figDir, ...
    'Fig2_PredictionUncertainty.png');

pdfFile = fullfile(figDir, ...
    'Fig2_PredictionUncertainty.pdf');

exportgraphics(fig,pngFile,'Resolution',600);
exportgraphics(fig,pdfFile,'ContentType','vector');

fprintf('\nFigure 2 generated successfully.\n');
fprintf('PNG: %s\n',pngFile);
fprintf('PDF: %s\n',pdfFile);
