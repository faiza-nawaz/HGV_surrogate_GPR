%% RunLeakageFreeEvaluation.m
% Zero-leakage evaluation: analytical prior parameters are fitted strictly
% on each training split before training residual GPR models.
%
% Reproduces:
%   1. 7-model stratified comparison + Wilcoxon tests (30 splits)
%   2. Split-conformal 80% calibration (30 splits, 50/30/20)

clear; clc;

scriptFolder  = fileparts(mfilename('fullpath'));
projectRoot   = fileparts(scriptFolder);
addpath(fullfile(projectRoot, 'Models'));

dataFolder    = fullfile(projectRoot, 'Data');
resultsFolder = fullfile(projectRoot, 'Results');
if ~exist(resultsFolder, 'dir'), mkdir(resultsFolder); end

vehicles  = {'CAV-L', 'CAV-H'};
dataFiles = {'CAVL_Observations.csv', 'CAVH_Observations.csv'};

methodNames = { ...
    'Duan Refitted [5]', ...
    'Poly2 (cf. [22])', ...
    'Conventional GPR', ...
    'Adapted DFS [6]', ...
    'Unconstrained GPR', ...
    'Mach-Only Constrained', ...
    'Proposed Flexible GPR'};

numSplits     = 30;
baseSeed      = 42;
trainFraction = 0.70;
gridSize      = 50;
tol           = 1e-8;

%% ========================================================================
%  PART 1: 7-MODEL STRATIFIED BENCHMARK (TRAINING-ONLY ANALYTICAL PRIOR)
%  ========================================================================
records = cell(0, 12);

for v = 1:numel(vehicles)
    vehicle = vehicles{v};
    T = readtable(fullfile(dataFolder, dataFiles{v}));
    M = T.Mach(:); A = T.AlphaDeg(:); CL = T.CL(:); CD = T.CD(:);

    machGrid  = linspace(min(M), max(M), gridSize);
    alphaGrid = linspace(min(A), max(A), gridSize);
    [MG, AG]  = meshgrid(machGrid, alphaGrid);
    alphaGroups = unique(A);

    for s = 1:numSplits
        rng(baseSeed + s - 1);

        trainIdx = false(size(M));
        testIdx  = false(size(M));
        for a = 1:numel(alphaGroups)
            idx = find(A == alphaGroups(a));
            idx = idx(randperm(numel(idx)));
            nG  = numel(idx);
            nTr = max(1, min(nG - 1, floor(trainFraction * nG)));
            trainIdx(idx(1:nTr)) = true;
            testIdx(idx(nTr+1:end)) = true;
        end

        Mtr = M(trainIdx); Atr = A(trainIdx); CLtr = CL(trainIdx); CDtr = CD(trainIdx);
        Mte = M(testIdx);  Ate = A(testIdx);  CLte = CL(testIdx);  CDte = CD(testIdx);

        % 1. Fit Duan analytical prior STRICTLY on training split
        [pCL, pCD] = fitDuanPrior(Mtr, Atr, CLtr, CDtr);
        [CL0tr, CD0tr] = evalDuanPrior(pCL, pCD, Mtr, Atr);
        [CL0te, CD0te] = evalDuanPrior(pCL, pCD, Mte, Ate);
        [CL0g,  CD0g]  = evalDuanPrior(pCL, pCD, MG(:), AG(:));

        % 2. Poly2
        muM = mean(Mtr); sdM = max(std(Mtr), 1e-8);
        muA = mean(Atr); sdA = max(std(Atr), 1e-8);
        XtrP = polyDesign(Mtr, Atr, muM, sdM, muA, sdA);
        bCL  = XtrP \ CLtr;
        bCD  = XtrP \ CDtr;

        % 3. Conventional GPR
        mConv = AerodynamicGPRBaseline();
        mConv.train(Mtr, Atr, CLtr, CDtr);

        % 4. Adapted DFS
        mDFS = Ma2025DFSSurrogate();
        mDFS.train(Mtr, Atr, CLtr, CDtr);

        % Residuals relative to training-only analytical prior
        rCLtr  = CLtr - CL0tr;
        rCDtr  = CDtr - CD0tr;
        zCDtr  = log(CDtr ./ CD0tr);

        % 5. Unconstrained residual GPR
        gpUncCL = fitrgp([Mtr, Atr], rCLtr, 'KernelFunction', 'ardsquaredexponential', ...
            'BasisFunction', 'constant', 'Standardize', true, 'FitMethod', 'exact', 'PredictMethod', 'exact');
        gpUncCD = fitrgp([Mtr, Atr], rCDtr, 'KernelFunction', 'ardsquaredexponential', ...
            'BasisFunction', 'constant', 'Standardize', true, 'FitMethod', 'exact', 'PredictMethod', 'exact');

        % 6. Mach-only constrained GPR
        gpMachCL = fitrgp(Mtr, rCLtr, 'KernelFunction', 'squaredexponential', ...
            'BasisFunction', 'constant', 'Standardize', true, 'FitMethod', 'exact', 'PredictMethod', 'exact');
        gpMachCD = fitrgp(Mtr, zCDtr, 'KernelFunction', 'squaredexponential', ...
            'BasisFunction', 'constant', 'Standardize', true, 'FitMethod', 'exact', 'PredictMethod', 'exact');

        % 7. Proposed flexible GPR (reuses gpUncCL for lift + log-drag GP)
        gpFlexCD = fitrgp([Mtr, Atr], zCDtr, 'KernelFunction', 'ardsquaredexponential', ...
            'BasisFunction', 'constant', 'Standardize', true, 'FitMethod', 'exact', 'PredictMethod', 'exact');

        % --- Test predictions ---
        CL1 = CL0te; CD1 = CD0te;
        XteP = polyDesign(Mte, Ate, muM, sdM, muA, sdA);
        CL2 = XteP * bCL; CD2 = XteP * bCD;
        [CL3, CD3] = mConv.predict(Mte, Ate);
        [CL4, CD4] = mDFS.predict(Mte, Ate);

        CL5 = CL0te + predict(gpUncCL, [Mte, Ate]);
        CD5 = CD0te + predict(gpUncCD, [Mte, Ate]);
        CL6 = CL0te + predict(gpMachCL, Mte);
        CD6 = CD0te .* exp(predict(gpMachCD, Mte));
        CL7 = CL5; % raw lift (identical additive GP)
        CD7 = CD0te .* exp(predict(gpFlexCD, [Mte, Ate])); % raw log-drag

        predTeCL = {CL1, CL2, CL3, CL4, CL5, CL6, CL7};
        predTeCD = {CD1, CD2, CD3, CD4, CD5, CD6, CD7};

        % --- 50x50 Grid predictions ---
        CLg1 = CL0g; CDg1 = CD0g;
        XgP  = polyDesign(MG(:), AG(:), muM, sdM, muA, sdA);
        CLg2 = XgP * bCL; CDg2 = XgP * bCD;
        [CLg3, CDg3] = mConv.predict(MG(:), AG(:));
        [CLg4, CDg4] = mDFS.predict(MG(:), AG(:));

        CLg5 = CL0g + predict(gpUncCL, [MG(:), AG(:)]);
        CDg5 = CD0g + predict(gpUncCD, [MG(:), AG(:)]);
        CLg6 = CL0g + predict(gpMachCL, MG(:));
        CDg6 = CD0g .* exp(predict(gpMachCD, MG(:)));

        CLg7_raw = CLg5;
        CDg7_raw = CD0g .* exp(predict(gpFlexCD, [MG(:), AG(:)]));
        [CLg7, CDg7] = projectGrid(MG(:), AG(:), CLg7_raw, CDg7_raw, 1e-8);

        predGCL = {CLg1, CLg2, CLg3, CLg4, CLg5, CLg6, CLg7};
        predGCD = {CDg1, CDg2, CDg3, CDg4, CDg5, CDg6, CDg7};

        for m = 1:numel(methodNames)
            pCL = predTeCL{m}(:); pCD = predTeCD{m}(:);
            rmseCL = sqrt(mean((pCL - CLte).^2));
            rmseCD = sqrt(mean((pCD - CDte).^2));
            maeCL  = mean(abs(pCL - CLte));
            maeCD  = mean(abs(pCD - CDte));

            CLg = reshape(predGCL{m}, size(MG));
            CDg = reshape(predGCD{m}, size(MG));
            negD = sum(CDg(:) <= 0);
            lViol = sum(diff(CLg, 1, 1) < -tol, 'all');
            dViol = sum(diff(CDg, 1, 1) < -tol, 'all');

            records(end+1, :) = {vehicle, s, methodNames{m}, ...
                numel(Mtr), numel(Mte), rmseCL, rmseCD, maeCL, maeCD, ...
                negD, lViol, dViol}; %#ok<SAGROW>
        end
    end
end

detailTable = cell2table(records, 'VariableNames', { ...
    'Vehicle', 'Split', 'Method', 'NTrain', 'NTest', ...
    'RMSE_CL', 'RMSE_CD', 'MAE_CL', 'MAE_CD', ...
    'NegativeDrag', 'LiftViolations', 'DragViolations'});

writetable(detailTable, fullfile(resultsFolder, 'LeakageFree_AllModels_Detailed.csv'));

% Summary + Violation %
summaryRows = cell(0, 8);
for v = 1:numel(vehicles)
    for m = 1:numel(methodNames)
        idx = strcmp(detailTable.Vehicle, vehicles{v}) & strcmp(detailTable.Method, methodNames{m});
        sub = detailTable(idx, :);
        violPct = 100 * mean(sub.LiftViolations + sub.DragViolations) / (2 * 49 * 50);
        summaryRows(end+1, :) = {vehicles{v}, methodNames{m}, ...
            mean(sub.RMSE_CL), std(sub.RMSE_CL), ...
            mean(sub.RMSE_CD), std(sub.RMSE_CD), ...
            mean(sub.NegativeDrag), violPct}; %#ok<SAGROW>
    end
end

summaryTable = cell2table(summaryRows, 'VariableNames', { ...
    'Vehicle', 'Method', 'MeanRMSE_CL', 'StdRMSE_CL', ...
    'MeanRMSE_CD', 'StdRMSE_CD', 'MeanNegDrag', 'ViolPct'});

fprintf('\n===== LEAKAGE-FREE 7-MODEL SUMMARY =====\n');
disp(summaryTable);
writetable(summaryTable, fullfile(resultsFolder, 'LeakageFree_AllModels_Summary.csv'));

% Wilcoxon tests vs Proposed
baselines = {'Duan Refitted [5]', 'Poly2 (cf. [22])', 'Conventional GPR', 'Adapted DFS [6]'};
sigRows = cell(0, 6);
for v = 1:numel(vehicles)
    for c = 1:2
        col = iff(c==1, 'RMSE_CL', 'RMSE_CD');
        cLbl = iff(c==1, 'CL', 'CD');
        subP = sortrows(detailTable(strcmp(detailTable.Vehicle, vehicles{v}) & ...
            strcmp(detailTable.Method, 'Proposed Flexible GPR'), :), 'Split');
        xP = subP.(col);
        for b = 1:numel(baselines)
            subB = sortrows(detailTable(strcmp(detailTable.Vehicle, vehicles{v}) & ...
                strcmp(detailTable.Method, baselines{b}), :), 'Split');
            p = signrank(xP, subB.(col));
            sigRows(end+1, :) = {vehicles{v}, cLbl, baselines{b}, mean(xP), mean(subB.(col)), p}; %#ok<SAGROW>
        end
    end
end
sigTable = cell2table(sigRows, 'VariableNames', {'Vehicle','Coeff','Baseline','MeanProp','MeanBase','p_value'});
fprintf('\n===== LEAKAGE-FREE WILCOXON TESTS =====\n');
disp(sigTable);

%% ========================================================================
%  PART 2: LEAKAGE-FREE CONFORMAL CALIBRATION (50/30/20 SPLITS)
%  ========================================================================
zNom = 1.28155156554460;
epsVal = 1e-8;
calRows = cell(0, 7);

for v = 1:numel(vehicles)
    vehicle = vehicles{v};
    T = readtable(fullfile(dataFolder, dataFiles{v}));
    M = T.Mach(:); A = T.AlphaDeg(:); CL = T.CL(:); CD = T.CD(:);
    n = numel(M);

    for s = 1:numSplits
        rng(baseSeed + s - 1);
        idx = randperm(n);
        nTr = floor(0.50*n); nCal = floor(0.30*n);
        trIdx = idx(1:nTr); calIdx = idx(nTr+1:nTr+nCal); teIdx = idx(nTr+nCal+1:end);

        [pCL, pCD] = fitDuanPrior(M(trIdx), A(trIdx), CL(trIdx), CD(trIdx));
        [CL0tr, CD0tr]   = evalDuanPrior(pCL, pCD, M(trIdx), A(trIdx));
        [CL0cal, CD0cal] = evalDuanPrior(pCL, pCD, M(calIdx), A(calIdx));
        [CL0te, CD0te]   = evalDuanPrior(pCL, pCD, M(teIdx), A(teIdx));

        gpCL = fitrgp([M(trIdx), A(trIdx)], CL(trIdx) - CL0tr, ...
            'KernelFunction', 'ardsquaredexponential', 'BasisFunction', 'constant', ...
            'Standardize', true, 'FitMethod', 'exact', 'PredictMethod', 'exact');
        gpCD = fitrgp([M(trIdx), A(trIdx)], log(CD(trIdx) ./ CD0tr), ...
            'KernelFunction', 'ardsquaredexponential', 'BasisFunction', 'constant', ...
            'Standardize', true, 'FitMethod', 'exact', 'PredictMethod', 'exact');

        [rCLc, sCLc]   = predict(gpCL, [M(calIdx), A(calIdx)]);
        [zCDc, sLogDc] = predict(gpCD, [M(calIdx), A(calIdx)]);
        [rCLt, sCLt]   = predict(gpCL, [M(teIdx),  A(teIdx)]);
        [zCDt, sLogDt] = predict(gpCD, [M(teIdx),  A(teIdx)]);

        muCLc = CL0cal + rCLc;  muLogDc = log(CD0cal) + zCDc;
        muCLt = CL0te  + rCLt;  muLogDt = log(CD0te)  + zCDt;

        scCL = sort(abs(CL(calIdx) - muCLc) ./ max(sCLc, epsVal));
        scCD = sort(abs(log(CD(calIdx)) - muLogDc) ./ max(sLogDc, epsVal));
        rk = ceil((numel(scCL) + 1) * 0.80);
        qCL = scCL(rk); qCD = scCD(rk);

        % CL metrics
        nomL = muCLt - zNom*sCLt; nomU = muCLt + zNom*sCLt;
        calL = muCLt - qCL*sCLt;  calU = muCLt + qCL*sCLt;
        calRows(end+1, :) = {vehicle, 'CL', mean(CL(teIdx)>=nomL & CL(teIdx)<=nomU), ...
            mean(CL(teIdx)>=calL & CL(teIdx)<=calU), mean(nomU-nomL), mean(calU-calL), s}; %#ok<SAGROW>

        % CD metrics
        nomDL = exp(muLogDt - zNom*sLogDt); nomDU = exp(muLogDt + zNom*sLogDt);
        calDL = exp(muLogDt - qCD*sLogDt);  calDU = exp(muLogDt + qCD*sLogDt);
        calRows(end+1, :) = {vehicle, 'CD', mean(CD(teIdx)>=nomDL & CD(teIdx)<=nomDU), ...
            mean(CD(teIdx)>=calDL & CD(teIdx)<=calDU), mean(nomDU-nomDL), mean(calDU-calDL), s}; %#ok<SAGROW>
    end
end

calT = cell2table(calRows, 'VariableNames', {'Vehicle','Coeff','NomPICP','CalPICP','NomMPIW','CalMPIW','Split'});
calSum = cell(0, 7);
for v = 1:numel(vehicles)
    for c = 1:2
        cLbl = iff(c==1, 'CL', 'CD');
        sub = calT(strcmp(calT.Vehicle, vehicles{v}) & strcmp(calT.Coeff, cLbl), :);
        nM = mean(sub.NomMPIW); cM = mean(sub.CalMPIW);
        calSum(end+1, :) = {vehicles{v}, cLbl, 100*mean(sub.NomPICP), 100*mean(sub.CalPICP), nM, cM, cM/nM}; %#ok<SAGROW>
    end
end
calSumT = cell2table(calSum, 'VariableNames', {'Vehicle','Coeff','NomPICP','CalPICP','NomMPIW','CalMPIW','Ratio'});
fprintf('\n===== LEAKAGE-FREE 80%% CALIBRATION SUMMARY =====\n');
disp(calSumT);
writetable(calSumT, fullfile(resultsFolder, 'LeakageFree_Calibration_Summary.csv'));

%% ========================================================================
%  HELPER FUNCTIONS
%  ========================================================================
function [paramsCL, paramsCD] = fitDuanPrior(M, A, CL, CD)
    M = M(:); A = A(:); CL = CL(:); CD = CD(:);
    c3Grid = linspace(-1.0, -0.03, 40);

    % Lift: cL1*A + cL2*exp(cL3*M) + cL0
    bestErrL = Inf; bestC3L = -0.20;
    for c3 = c3Grid
        X = [A, exp(c3 * M), ones(numel(M), 1)];
        b = X \ CL;
        err = sum((X * b - CL).^2);
        if err < bestErrL, bestErrL = err; bestC3L = c3; end
    end
    cL3 = fminbnd(@(c3) liftObj(c3, M, A, CL), max(-1.2, bestC3L-0.08), min(-0.01, bestC3L+0.08));
    XL  = [A, exp(cL3 * M), ones(numel(M), 1)];
    bL  = XL \ CL;
    paramsCL = [bL(1), bL(2), cL3, bL(3)];

    % Drag: cD1*A^2 + cD2*exp(cD3*M) + cD0 (cD1,cD2 >= 0, cD0 >= 1e-4)
    bestErrD = Inf; bestC3D = -0.35;
    for c3 = c3Grid
        X = [A.^2, exp(c3 * M), ones(numel(M), 1)];
        b = lsqnonneg(X, max(CD - 1e-4, 0));
        err = sum((X * b + 1e-4 - CD).^2);
        if err < bestErrD, bestErrD = err; bestC3D = c3; end
    end
    cD3 = fminbnd(@(c3) dragObj(c3, M, A, CD), max(-1.2, bestC3D-0.08), min(-0.01, bestC3D+0.08));
    XD  = [A.^2, exp(cD3 * M), ones(numel(M), 1)];
    bD  = lsqnonneg(XD, max(CD - 1e-4, 0));
    paramsCD = [bD(1), bD(2), cD3, bD(3) + 1e-4];
end

function err = liftObj(c3, M, A, CL)
    X = [A, exp(c3 * M), ones(numel(M), 1)];
    b = X \ CL;
    err = sum((X * b - CL).^2);
end

function err = dragObj(c3, M, A, CD)
    X = [A.^2, exp(c3 * M), ones(numel(M), 1)];
    b = lsqnonneg(X, max(CD - 1e-4, 0));
    err = sum((X * b + 1e-4 - CD).^2);
end

function [CL0, CD0] = evalDuanPrior(pCL, pCD, M, A)
    M = M(:); A = A(:);
    CL0 = pCL(1).*A + pCL(2).*exp(pCL(3).*M) + pCL(4);
    CD0 = pCD(1).*(A.^2) + pCD(2).*exp(pCD(3).*M) + pCD(4);
end

function [CL, CD] = projectGrid(M, A, CL, CD, minDrag)
    uM = unique(M);
    for k = 1:numel(uM)
        idx = find(M == uM(k));
        if numel(idx) < 2, continue; end
        [~, ord] = sort(A(idx));
        sIdx = idx(ord);
        CL(sIdx) = cummax(CL(sIdx));
        CD(sIdx) = max(cummax(CD(sIdx)), minDrag);
    end
    CD = max(CD, minDrag);
end

function X = polyDesign(M, A, muM, sdM, muA, sdA)
    Ms = (M(:) - muM) ./ sdM;
    As = (A(:) - muA) ./ sdA;
    X  = [ones(numel(Ms), 1), Ms, As, Ms .* As, Ms.^2, As.^2];
end

function out = iff(cond, a, b)
    if cond, out = a; else, out = b; end
end