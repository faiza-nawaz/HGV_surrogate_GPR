%% GenerateStatisticalFigure.m
% Statistical aerodynamic surrogate comparison (log-scale boxplot)
% Reads AllModels_Comparison_Detailed.csv (30 repeated stratified splits).

clear; clc; close all;

%% 1. Project paths
scriptFolder  = fileparts(mfilename('fullpath'));
projectRoot   = fileparts(scriptFolder);
resultsFolder = fullfile(projectRoot, 'Results');
figuresFolder = fullfile(projectRoot, 'Figures');
if ~exist(figuresFolder, 'dir'), mkdir(figuresFolder); end

resultsFile = fullfile(resultsFolder, 'AllModels_Comparison_Detailed.csv');
assert(isfile(resultsFile), ...
    'Run CompareAllAerodynamicModels.m first to generate %s.', resultsFile);

T = readtable(resultsFile);

%% 2. Methods to display in the external comparison boxplot
% (Unconstrained and Mach-only ablations are reported in Table I / Fig. 4.)
methods = { ...
    'Duan Analytical', ...
    'Poly2 (Xu2024 Class)', ...
    'Conventional GPR', ...
    'Adapted Ma DFS', ...
    'Proposed Flexible GPR'};

methodLabels = { ...
    'Duan analytical [5]', ...
    '2nd-order polynomial ([22])', ...
    'Conventional GPR', ...
    'Adapted DFS ([6])', ...
    'Proposed flexible GPR'};

colors = [ ...
    0.45 0.45 0.45; ... % Gray: Duan
    0.15 0.62 0.56; ... % Teal: Poly2
    0.89 0.46 0.16; ... % Orange: Conventional GPR
    0.49 0.34 0.66; ... % Purple: Adapted DFS
    0.06 0.36 0.65];    % Blue: Proposed Flexible GPR

vehicles     = {'CAV-L', 'CAV-L', 'CAV-H', 'CAV-H'};
coeffCols    = {'RMSE_CL', 'RMSE_CD', 'RMSE_CL', 'RMSE_CD'};
categoryLabels = {'CAV-L: C_L', 'CAV-L: C_D', 'CAV-H: C_L', 'CAV-H: C_D'};

offsets = [-0.30, -0.15, 0.00, 0.15, 0.30];

%% 3. Create figure
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 7.6 4.1]);
ax  = axes(fig);
hold(ax, 'on');

for c = 1:4
    vMask = strcmp(T.Vehicle, vehicles{c});
    for m = 1:numel(methods)
        mMask = strcmp(T.Method, methods{m});
        vals  = T.(coeffCols{c})(vMask & mMask);

        assert(~isempty(vals), 'Missing values for %s / %s', ...
            categoryLabels{c}, methods{m});

        pos = (c + offsets(m)) * ones(numel(vals), 1);

        boxchart(ax, pos, vals, ...
            'BoxFaceColor', colors(m,:), ...
            'BoxEdgeColor', colors(m,:), ...
            'MarkerColor',  colors(m,:), ...
            'BoxWidth', 0.11, ...
            'MarkerStyle', 'o');
    end
end

%% 4. Formatting
set(ax, 'FontName', 'Times New Roman', 'FontSize', 14, ...
    'LineWidth', 0.8, 'Layer', 'top', 'YScale', 'log');

ax.XTick = 1:4;
ax.XTickLabel = categoryLabels;
xlim(ax, [0.50 4.50]);
ylim(ax, [1e-3, 2.2e-1]);

xlabel(ax, 'Vehicle configuration and coefficient');
ylabel(ax, 'Held-out RMSE (log scale)');
title(ax, 'Repeated-Split Aerodynamic Prediction Accuracy', 'FontWeight', 'normal');
grid(ax, 'on');
box(ax, 'on');

% Remove the floating axes toolbar icon
if ~isempty(ax.Toolbar)
    ax.Toolbar.Visible = 'off';
end
disableDefaultInteractivity(ax);

%% 5. Legend inside bottom-right corner
legendHandles = gobjects(numel(methods), 1);
for m = 1:numel(methods)
    legendHandles(m) = plot(ax, nan, nan, 's', ...
        'MarkerFaceColor', colors(m,:), ...
        'MarkerEdgeColor', colors(m,:), ...
        'MarkerSize', 7, ...
        'LineStyle', 'none');
end

lgd = legend(ax, legendHandles, methodLabels, ...
    'Location', 'southeast', ...
    'NumColumns', 2, ...
    'FontSize', 14);
lgd.Box = 'on';
lgd.Color = 'w';
lgd.EdgeColor = [0.75 0.75 0.75];

%% 6. Export
pngFile = fullfile(figuresFolder, 'Fig3_Statistical_RMSE_Comparison.png');
pdfFile = fullfile(figuresFolder, 'Fig3_Statistical_RMSE_Comparison.pdf');

exportgraphics(fig, pngFile, 'Resolution', 600);
exportgraphics(fig, pdfFile, 'ContentType', 'vector');

fprintf('Statistical comparison figure saved:\n  %s\n  %s\n', pngFile, pdfFile);