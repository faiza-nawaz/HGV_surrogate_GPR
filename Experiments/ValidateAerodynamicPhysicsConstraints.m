
%% ValidateAerodynamicPhysicsConstraints.m
% Physical constraint validation for CAV-L and CAV-H
% Hypersonic aerodynamic surrogate modeling

clear;
clc;
close all;

%% Project paths
scriptFolder = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptFolder);

dataFolder = fullfile(projectRoot,'Data');
figureFolder = fullfile(projectRoot,'Figures');

if ~exist(figureFolder,'dir')
    mkdir(figureFolder);
end

%% Vehicle configurations
vehicles = {'CAV-L','CAV-H'};
files = {'CAVL_Observations.csv', ...
         'CAVH_Observations.csv'};

figure('Color','w','Position',[100 100 1100 750]);

for k = 1:2

    %% Load observations
    T = readtable(fullfile(dataFolder,files{k}));

    M = T.Mach;
    alpha = T.AlphaDeg;
    CLobs = T.CL;
    CDobs = T.CD;

    %% Define analytical aerodynamic models
    if k == 1
        CLfun = @(m,a) 0.0366.*a + ...
            0.2664.*exp(-0.20.*m) - 0.1177;

        CDfun = @(m,a) 0.000753.*a.^2 + ...
            0.27.*exp(-0.407.*m) + 0.0442;

        dCLda = @(m,a) 0.0366 + zeros(size(a));
        dCDda = @(m,a) 2*0.000753.*a;

    else
        CLfun = @(m,a) 0.0513.*a + ...
            0.2945.*exp(-0.1028.*m) - 0.2317;

        CDfun = @(m,a) 0.000724.*a.^2 + ...
            0.406.*exp(-0.323.*m) + 0.024;

        dCLda = @(m,a) 0.0513 + zeros(size(a));
        dCDda = @(m,a) 2*0.000724.*a;
    end

    %% Evaluation grid
    Mgrid = linspace(min(M),max(M),100);
    Agrid = linspace(min(alpha),max(alpha),100);

    [MG,AG] = meshgrid(Mgrid,Agrid);

    CL = CLfun(MG,AG);
    CD = CDfun(MG,AG);

    dCL = dCLda(MG,AG);
    dCD = dCDda(MG,AG);

    %% Physical constraint checks
    dragPositive = all(CD(:)>0);
    liftMonotonic = all(dCL(:)>=0);
    dragMonotonic = all(dCD(:)>=0);

    fprintf('\n===== %s Physics Validation =====\n', ...
        vehicles{k});

    fprintf('Drag positivity: %d\n',dragPositive);
    fprintf('Lift monotonicity: %d\n',liftMonotonic);
    fprintf('Drag monotonicity: %d\n',dragMonotonic);

    fprintf('Minimum CD: %.6f\n',min(CD(:)));
    fprintf('Minimum dCL/dAlpha: %.6f\n',min(dCL(:)));
    fprintf('Minimum dCD/dAlpha: %.6f\n',min(dCD(:)));

    %% Observation consistency
    CLmodel = CLfun(M,alpha);
    CDmodel = CDfun(M,alpha);

    fprintf('CL analytical RMSE: %.6f\n', ...
        sqrt(mean((CLobs-CLmodel).^2)));

    fprintf('CD analytical RMSE: %.6f\n', ...
        sqrt(mean((CDobs-CDmodel).^2)));

    %% Plot CL
    subplot(2,2,2*k-1);

    surf(MG,AG,CL,'EdgeColor','none');
    hold on;

    scatter3(M,alpha,CLobs,45,'k','filled');

    xlabel('Mach');
    ylabel('Angle of attack (deg)');
    zlabel('C_L');

    title([vehicles{k},' Lift']);
    grid on;
    view(40,25);

    %% Plot CD
    subplot(2,2,2*k);

    surf(MG,AG,CD,'EdgeColor','none');
    hold on;

    scatter3(M,alpha,CDobs,45,'k','filled');

    xlabel('Mach');
    ylabel('Angle of attack (deg)');
    zlabel('C_D');

    title([vehicles{k},' Drag']);
    grid on;
    view(40,25);

end

%% Export figure
exportgraphics(gcf, ...
    fullfile(figureFolder, ...
    'PhysicsConstraintValidation.png'), ...
    'Resolution',600);

fprintf('\nPhysics validation completed.\n');
