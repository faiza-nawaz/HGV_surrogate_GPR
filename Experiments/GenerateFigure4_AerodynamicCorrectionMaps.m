%% GenerateFigure4_AerodynamicCorrectionMaps.m
% IEEE Conference Paper - Figure 4
% Physics-informed aerodynamic correction maps
%
% Four panels:
% (a) CAV-L lift correction
% (b) CAV-L drag correction
% (c) CAV-H lift correction
% (d) CAV-H drag correction
%
% Models are trained on all available observations.
% Corrections are relative to the analytical prior.
% These maps are NOT ground-truth prediction errors.

clear; clc; close all;

%% Project paths
root = fileparts(fileparts(mfilename('fullpath')));

addpath(fullfile(root,'Models'));

dataDir = fullfile(root,'Data');
figDir = fullfile(root,'Figures');

if ~exist(figDir,'dir')
    mkdir(figDir);
end

%% Settings
vehicles = {'CAV-L','CAV-H'};

dataFiles = {'CAVL_Observations.csv', ...
             'CAVH_Observations.csv'};

gridN = 150;

% Diverging blue-white-red colormap
nColors = 256;
halfN = nColors/2;

blueToWhite = [ ...
    linspace(0.08,1,halfN)', ...
    linspace(0.28,1,halfN)', ...
    linspace(0.80,1,halfN)'];

whiteToRed = [ ...
    linspace(1,0.85,halfN)', ...
    linspace(1,0.12,halfN)', ...
    linspace(1,0.12,halfN)'];

divergingMap = [blueToWhite;whiteToRed];

%% Compute correction maps first
maps = cell(2,2);
machMeshes = cell(2,1);
alphaMeshes = cell(2,1);
obsMach = cell(2,1);
obsAlpha = cell(2,1);

for v = 1:2

    T = readtable(fullfile(dataDir,dataFiles{v}));

    M = T.Mach(:);
    A = T.AlphaDeg(:);
    CL = T.CL(:);
    CD = T.CD(:);

    obsMach{v} = M;
    obsAlpha{v} = A;

    %% Train flexible physics-constrained GPR
    model = FlexiblePhysicsConstrainedGPR( ...
        vehicles{v});

    model.train(M,A,CL,CD);

    %% Evaluation grid
    machGrid = linspace(min(M),max(M),gridN);
    alphaGrid = linspace(min(A),max(A),gridN);

    [MG,AG] = meshgrid(machGrid,alphaGrid);

    Mq = MG(:);
    Aq = AG(:);

    %% Analytical aerodynamic baseline
    [CL0,CD0] = model.analyticalModel(Mq,Aq);

    %% Raw learned residual corrections
    rCL = predict(model.gpCL,[Mq,Aq]);
    zCD = predict(model.gpCD,[Mq,Aq]);

    CLraw = CL0+rCL;
    CDraw = CD0.*exp(zCD);

    %% Gridwise projected predictions
    [CLproj,CDproj] = model.predict(Mq,Aq);

    %% Corrections relative to analytical prior
    deltaCL = reshape(CLproj-CL0,size(MG));
    deltaCD = reshape(CDproj-CD0,size(MG));

    maps{v,1} = deltaCL;
    maps{v,2} = deltaCD;

    machMeshes{v} = MG;
    alphaMeshes{v} = AG;

    %% Report projection adjustments
    fprintf('\n%s:\n',vehicles{v});

    fprintf('Max CL projection adjustment: %.6g\n', ...
        max(abs(CLproj-CLraw)));

    fprintf('Max CD projection adjustment: %.6g\n', ...
        max(abs(CDproj-CDraw)));

    fprintf('CL correction range: [%.6g, %.6g]\n', ...
        min(deltaCL(:)),max(deltaCL(:)));

    fprintf('CD correction range: [%.6g, %.6g]\n', ...
        min(deltaCD(:)),max(deltaCD(:)));

end

%% Shared symmetric color limits for each coefficient
limits = zeros(1,2);

for c = 1:2

    maxAbs = max([ ...
        max(abs(maps{1,c}(:))), ...
        max(abs(maps{2,c}(:)))]);

    limits(c) = max(maxAbs,1e-8);

end

%% Create figure
fig = figure('Color','w', ...
    'Position',[80 80 1450 1000]);

tl = tiledlayout(2,2, ...
    'TileSpacing','compact', ...
    'Padding','compact');

panelLetters = {'a','b','c','d'};

for v = 1:2
    for c = 1:2

        tileIdx = (v-1)*2+c;
        ax = nexttile(tl,tileIdx);

        MG = machMeshes{v};
        AG = alphaMeshes{v};
        Z = maps{v,c};

        %% Filled contour map
        contourf(ax,MG,AG,Z,30, ...
            'LineColor','none');

        hold(ax,'on');

        %% Contour lines
        contour(ax,MG,AG,Z,12, ...
            'LineColor',[0.15 0.15 0.15], ...
            'LineWidth',0.45);

        %% Original aerodynamic observation locations
        scatter(ax,obsMach{v},obsAlpha{v}, ...
            38,'k','filled', ...
            'MarkerEdgeColor','w', ...
            'LineWidth',0.8);

        %% Formatting
        colormap(ax,divergingMap);

        clim(ax,[-limits(c),limits(c)]);

        cb = colorbar(ax);

        if c == 1
            cb.Label.String = '\Delta C_L';
            coeffName = 'Lift';
        else
            cb.Label.String = '\Delta C_D';
            coeffName = 'Drag';
        end

        xlabel(ax,'Mach number');
        ylabel(ax,'Angle of attack (deg)');

        title(ax,sprintf('(%s) %s: %s Correction', ...
            panelLetters{tileIdx}, ...
            vehicles{v},coeffName), ...
            'FontWeight','bold');

        grid(ax,'on');
        box(ax,'on');

        set(ax,'FontSize',11, ...
            'LineWidth',1.0, ...
            'Layer','top');

    end
end

%% Overall title
sgtitle(tl, ...
    'Spatial Distribution of Physics-Informed Aerodynamic Corrections', ...
    'FontWeight','bold', ...
    'FontSize',16);

%% Export
pngFile = fullfile(figDir, ...
    'Fig4_AerodynamicCorrectionMaps.png');

pdfFile = fullfile(figDir, ...
    'Fig4_AerodynamicCorrectionMaps.pdf');

exportgraphics(fig,pngFile,'Resolution',600);

exportgraphics(fig,pdfFile, ...
    'ContentType','vector');

fprintf('\nFigure 4 generated successfully.\n');
fprintf('PNG: %s\n',pngFile);
fprintf('PDF: %s\n',pdfFile);
