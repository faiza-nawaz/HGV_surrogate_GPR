%% BenchmarkComputationalComplexity.m
% Measures training time and 10,000-query inference time using timeit()
% for all aerodynamic surrogate formulations (CAV-H, N = 21).

clear; clc;

scriptFolder  = fileparts(mfilename('fullpath'));
projectRoot   = fileparts(scriptFolder);
addpath(fullfile(projectRoot, 'Models'));

dataFile   = fullfile(projectRoot, 'Data', 'CAVH_Observations.csv');
gridFile   = fullfile(projectRoot, 'Results', 'AerodynamicDatasets', 'CAVH_GPR_100x100.csv');
resultsDir = fullfile(projectRoot, 'Results');

T = readtable(dataFile);
M = T.Mach(:);
A = T.AlphaDeg(:);
CL = T.CL(:);
CD = T.CD(:);

% 10,000 random trajectory-like query points within CAV-H bounds
rng(42, 'twister');
Q  = 10000;
Mq = min(M) + (max(M) - min(M)) * rand(Q, 1);
Aq = min(A) + (max(A) - min(A)) * rand(Q, 1);

% Pre-standardization for Poly2
muM = mean(M); sdM = std(M);
muA = mean(A); sdA = std(A);
polyFn = @(m, a) [ones(numel(m),1), (m(:)-muM)/sdM, (a(:)-muA)/sdA, ...
    ((m(:)-muM)/sdM).*((a(:)-muA)/sdA), ((m(:)-muM)/sdM).^2, ((a(:)-muA)/sdA).^2];

%% 1. Training time benchmarks (in ms)
tTrain_Duan = NaN; % Fixed analytical equations (no training)

tTrain_Poly2 = 1000 * timeit(@() trainPoly2(polyFn, M, A, CL, CD));

tTrain_ConvGPR = 1000 * timeit(@() trainConvGPR(M, A, CL, CD));

tTrain_DFS = 1000 * timeit(@() trainDFS(M, A, CL, CD));

tTrain_FlexGPR = 1000 * timeit(@() trainFlexGPR(M, A, CL, CD));

%% 2. Train each model once for inference benchmarking
Xtr = polyFn(M, A);
betaCL = Xtr \ CL;
betaCD = Xtr \ CD;

mConv = AerodynamicGPRBaseline();
mConv.train(M, A, CL, CD);

mDFS = Ma2025DFSSurrogate();
mDFS.train(M, A, CL, CD);

mFlex = FlexiblePhysicsConstrainedGPR('CAV-H');
mFlex.train(M, A, CL, CD);

% Load 100x100 precomputed grid for lookup benchmark
assert(isfile(gridFile), 'Run GenerateCAVHAerodynamicDataset.m first.');
G = sortrows(readtable(gridFile), {'Mach', 'AlphaDeg'});
machGrid  = unique(G.Mach);
alphaGrid = unique(G.AlphaDeg);
CLgrid    = reshape(G.CL_Final, numel(alphaGrid), numel(machGrid));
CDgrid    = reshape(G.CD_Final, numel(alphaGrid), numel(machGrid));
sCLgrid   = reshape(G.SigmaCL_Nominal, numel(alphaGrid), numel(machGrid));
sCDgrid   = reshape(G.SigmaCD_Nominal, numel(alphaGrid), numel(machGrid));

%% 3. Inference time benchmarks for Q = 10,000 queries (in ms)
tQuery_Duan = 1000 * timeit(@() queryDuan(mFlex, Mq, Aq));

tQuery_Poly2 = 1000 * timeit(@() queryPoly2(polyFn, betaCL, betaCD, Mq, Aq));

tQuery_ConvGPR = 1000 * timeit(@() queryConvGPR(mConv, Mq, Aq));

tQuery_DFS = 1000 * timeit(@() queryDFS(mDFS, Mq, Aq));

tQuery_FlexGPR = 1000 * timeit(@() queryFlexGPR(mFlex, Mq, Aq));

tQuery_Grid = 1000 * timeit(@() queryGrid(machGrid, alphaGrid, ...
    CLgrid, CDgrid, sCLgrid, sCDgrid, Mq, Aq));

%% 4. Display & Save Summary
methods = { ...
    'Duan Analytical [5]'; ...
    '2nd-Order Poly. (cf. [22])'; ...
    'Conventional GPR'; ...
    'Adapted DFS (cf. [6])'; ...
    'Proposed Flexible GPR (Direct)'; ...
    'Proposed 100x100 Lookup Grid'};

trainMs = [tTrain_Duan; tTrain_Poly2; tTrain_ConvGPR; tTrain_DFS; tTrain_FlexGPR; tTrain_FlexGPR];
queryMs = [tQuery_Duan; tQuery_Poly2; tQuery_ConvGPR; tQuery_DFS; tQuery_FlexGPR; tQuery_Grid];
perQueryUs = 1000 * queryMs / Q; % microseconds per query

summary = table(methods, trainMs, queryMs, perQueryUs, ...
    'VariableNames', {'Method', 'TrainTime_ms', 'Query10k_ms', 'PerQuery_us'});

fprintf('\n===== COMPUTATIONAL COMPLEXITY BENCHMARK (N=%d, Q=%d) =====\n', numel(M), Q);
fprintf('MATLAB: %s | OS/Arch: %s\n\n', version, computer);
disp(summary);

writetable(summary, fullfile(resultsDir, 'ComputationalComplexity_Summary.csv'));

%% Helper functions
function trainPoly2(polyFn, M, A, CL, CD)
    X = polyFn(M, A);
    b1 = X \ CL; %#ok<NASGU>
    b2 = X \ CD; %#ok<NASGU>
end

function trainConvGPR(M, A, CL, CD)
    m = AerodynamicGPRBaseline();
    m.train(M, A, CL, CD);
end

function trainDFS(M, A, CL, CD)
    m = Ma2025DFSSurrogate();
    m.train(M, A, CL, CD);
end

function trainFlexGPR(M, A, CL, CD)
    m = FlexiblePhysicsConstrainedGPR('CAV-H');
    m.train(M, A, CL, CD);
end

function [cl, cd] = queryDuan(mFlex, Mq, Aq)
    [cl, cd] = mFlex.analyticalModel(Mq, Aq);
end

function [cl, cd] = queryPoly2(polyFn, bCL, bCD, Mq, Aq)
    X = polyFn(Mq, Aq);
    cl = X * bCL;
    cd = X * bCD;
end

function [cl, cd, scl, scd] = queryConvGPR(mConv, Mq, Aq)
    [cl, cd, scl, scd] = mConv.predict(Mq, Aq);
end

function [cl, cd] = queryDFS(mDFS, Mq, Aq)
    [cl, cd] = mDFS.predict(Mq, Aq);
end

function [cl, cd, scl, scd] = queryFlexGPR(mFlex, Mq, Aq)
    [cl, cd, scl, scd] = mFlex.predictRaw(Mq, Aq);
end

function [cl, cd, scl, scd] = queryGrid(mg, ag, CLg, CDg, sCLg, sCDg, Mq, Aq)
    cl  = interp2(mg, ag, CLg,  Mq, Aq, 'linear');
    cd  = interp2(mg, ag, CDg,  Mq, Aq, 'linear');
    scl = interp2(mg, ag, sCLg, Mq, Aq, 'linear');
    scd = interp2(mg, ag, sCDg, Mq, Aq, 'linear');
end