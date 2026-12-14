
%% GenerateFigure1_AerodynamicSurfaces.m
% IEEE Conference Paper - Figure 1
% Four-panel aerodynamic surrogate response surfaces
%
% Models trained on all available observations.
% Visualization only: not independent validation.

clear; clc; close all;

%% Project directories
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'Models'));

dataDir = fullfile(root,'Data');
figDir = fullfile(root,'Figures');

if ~exist(figDir,'dir')
    mkdir(figDir);
end

%% Figure settings
vehicles = {'CAV-L','CAV-H'};
files = {'CAVL_Observations.csv', ...
         'CAVH_Observations.csv'};

gridN = 100;

fig = figure('Color','w', ...
    'Position',[80 80 1500 1050]);

tiledlayout(2,2, ...
    'TileSpacing','compact', ...
    'Padding','compact');

for v = 1:2

    %% Load observations
    T = readtable(fullfile(dataDir,files{v}));

    M = T.Mach(:);
    A = T.AlphaDeg(:);
    CL = T.CL(:);
    CD = T.CD(:);

    %% Train flexible GPR
    model = FlexiblePhysicsConstrainedGPR( ...
        vehicles{v});

    model.train(M,A,CL,CD);

    %% Generate prediction grid
    machGrid = linspace(min(M),max(M),gridN);
    alphaGrid = linspace(min(A),max(A),gridN);

    [MG,AG] = meshgrid(machGrid,alphaGrid);

    [CLhat,CDhat] = model.predict( ...
        MG(:),AG(:));

    CLsurface = reshape(CLhat,size(MG));
    CDsurface = reshape(CDhat,size(MG));

    %% Lift surface
    nexttile((v-1)*2+1);

    surf(MG,AG,CLsurface, ...
        'EdgeColor','none', ...
        'FaceAlpha',0.96);

    hold on;

    scatter3(M,A,CL,65, ...
        'k','filled', ...
        'MarkerEdgeColor','w', ...
        'LineWidth',0.8);

    contour3(MG,AG,CLsurface,15, ...
        'LineColor',[0.15 0.15 0.15], ...
        'LineWidth',0.55);

    shading interp;
    colormap(gca,turbo);
    colorbar;

    xlabel('Mach number');
    ylabel('Angle of attack (deg)');
    zlabel('Lift coefficient C_L');

    title(sprintf('(%s) %s: Lift Surface', ...
        char('a'+(v-1)*2),vehicles{v}), ...
        'FontWeight','bold');

    view(45,28);
    grid on;
    box on;
    set(gca,'FontSize',11);

    %% Drag surface
    nexttile((v-1)*2+2);

    surf(MG,AG,CDsurface, ...
        'EdgeColor','none', ...
        'FaceAlpha',0.96);

    hold on;

    scatter3(M,A,CD,65, ...
        'k','filled', ...
        'MarkerEdgeColor','w', ...
        'LineWidth',0.8);

    contour3(MG,AG,CDsurface,15, ...
        'LineColor',[0.15 0.15 0.15], ...
        'LineWidth',0.55);

    shading interp;
    colormap(gca,turbo);
    colorbar;

    xlabel('Mach number');
    ylabel('Angle of attack (deg)');
    zlabel('Drag coefficient C_D');

    title(sprintf('(%s) %s: Drag Surface', ...
        char('b'+(v-1)*2),vehicles{v}), ...
        'FontWeight','bold');

    view(45,28);
    grid on;
    box on;
    set(gca,'FontSize',11);

end

%% Export publication figures
pngFile = fullfile(figDir, ...
    'Fig1_AerodynamicSurrogateSurfaces.png');

pdfFile = fullfile(figDir, ...
    'Fig1_AerodynamicSurrogateSurfaces.pdf');

exportgraphics(fig,pngFile,'Resolution',600);
exportgraphics(fig,pdfFile,'ContentType','vector');

fprintf('\nFigure 1 generated successfully.\n');
fprintf('PNG: %s\n',pngFile);
fprintf('PDF: %s\n',pdfFile);
