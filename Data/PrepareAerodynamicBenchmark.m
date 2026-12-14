
%% PrepareAerodynamicBenchmark.m
% Conference paper: Physics-Constrained Aerodynamic
% Surrogate Modeling with Calibrated Uncertainty
%
% Source: Duan et al. (2010), Appendix Tables 3 and 4
% AoA in degrees; coefficients dimensionless.

clearvars;
clc;

%% CAV-L aerodynamic database

cavL.vehicle = 'CAV-L';
cavL.Mach = [3.5 5 8 15 20 23];
cavL.alphaDeg = [10 15 20];

cavL.CL = [
    0.3401 0.3264 0.3108 0.2856 0.2760 0.2739;
    0.5786 0.5358 0.4883 0.4491 0.4349 0.4319;
    0.7975 0.7291 0.6713 0.6137 0.5975 0.5966
    ];

cavL.CD = [
    0.1838 0.1483 0.1295 0.1226 0.1210 0.1217;
    0.2691 0.2505 0.2308 0.2178 0.2150 0.2159;
    0.4197 0.3861 0.3599 0.3388 0.3370 0.3409
    ];

%% CAV-H aerodynamic database

cavH.vehicle = 'CAV-H';
cavH.Mach = [3.5 5 8 10 15 20 23];
cavH.alphaDeg = [10 15 20];

cavH.CL = [
    0.4500 0.4250 0.4000 0.3800 0.3700 0.3600 0.3500;
    0.7400 0.7000 0.6700 0.6300 0.6000 0.5700 0.5570;
    1.0500 1.0000 0.9500 0.9000 0.8500 0.8000 0.7800
    ];

cavH.CD = [
    0.2045 0.1700 0.1290 0.1090 0.1090 0.1090 0.1090;
    0.2960 0.2630 0.2240 0.1970 0.1950 0.1920 0.1920;
    0.4770 0.4230 0.3540 0.3100 0.3050 0.3000 0.3000
    ];

%% Convert coefficient grids into observation tables

datasets = {cavL, cavH};

for k = 1:numel(datasets)

    d = datasets{k};

    [M, A] = meshgrid(d.Mach, d.alphaDeg);

    d.table = table( ...
        M(:), A(:), d.CL(:), d.CD(:), ...
        'VariableNames', ...
        {'Mach','AlphaDeg','CL','CD'});

    assert(height(d.table) == numel(d.CL));
    assert(all(isfinite(d.table{:,:}), 'all'));
    assert(all(d.table.CD > 0));

    datasets{k} = d;

    fprintf('%s: %d observations validated.\n', ...
        d.vehicle, height(d.table));
end

cavL = datasets{1};
cavH = datasets{2};

%% Save datasets
% Determine the Data folder from this script's location.
% Works regardless of MATLAB's current folder.

dataFolder = fileparts(mfilename('fullpath'));

assert(isfolder(dataFolder), ...
    'Unable to locate the Data folder.');

save(fullfile(dataFolder, 'AerodynamicBenchmark.mat'), ...
    'cavL', 'cavH');

writetable(cavL.table, ...
    fullfile(dataFolder, 'CAVL_Observations.csv'));

writetable(cavH.table, ...
    fullfile(dataFolder, 'CAVH_Observations.csv'));

fprintf('\nAerodynamic benchmark saved successfully.\n');
fprintf('CAV-L: %d observations\n', height(cavL.table));
fprintf('CAV-H: %d observations\n', height(cavH.table));
fprintf('Total: %d observations\n', ...
    height(cavL.table) + height(cavH.table));
