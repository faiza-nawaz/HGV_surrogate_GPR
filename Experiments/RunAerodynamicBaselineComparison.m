
%% RunAerodynamicBaselineComparison.m
% IEEE Conference Paper:
% Physics-Constrained Aerodynamic Surrogate Modeling
% with Calibrated Uncertainty for HGV Simulation
%
% Experiment 1: CAV-L literature baseline
% Reference: Duan et al. (2010), Eqs. (4)-(5)

clearvars;
clc;
close all;

%% 1. Define aerodynamic operating envelope

Mach = linspace(3.5, 23, 100);
alphaDeg = linspace(10, 20, 100);

[M, A] = meshgrid(Mach, alphaDeg);

%% 2. Published CAV-L aerodynamic equations
% Angle of attack is expressed in DEGREES.

CL = 0.0366 .* A ...
   + 0.2664 .* exp(-0.20 .* M) ...
   - 0.1177;

CD = 0.000753 .* A.^2 ...
   + 0.27 .* exp(-0.407 .* M) ...
   + 0.0442;

%% 3. Plot lift coefficient surface

figure('Color','w');

surf(M, A, CL, 'EdgeColor','none');
xlabel('Mach Number');
ylabel('Angle of Attack (deg)');
zlabel('Lift Coefficient C_L');

title('CAV-L Lift Coefficient - Duan et al. (2010)');
colorbar;
view(135,30);
grid on;

%% 4. Plot drag coefficient surface

figure('Color','w');

surf(M, A, CD, 'EdgeColor','none');
xlabel('Mach Number');
ylabel('Angle of Attack (deg)');
zlabel('Drag Coefficient C_D');

title('CAV-L Drag Coefficient - Duan et al. (2010)');
colorbar;
view(135,30);
grid on;

%% 5. Plot lift and drag versus Mach

alphaSelected = [10 15 20];

figure('Color','w');
hold on;

for k = 1:numel(alphaSelected)

    a = alphaSelected(k);

    CLcurve = 0.0366 .* a ...
        + 0.2664 .* exp(-0.20 .* Mach) ...
        - 0.1177;

    plot(Mach, CLcurve, 'LineWidth', 1.8, ...
        'DisplayName', sprintf('\\alpha = %d deg', a));
end

xlabel('Mach Number');
ylabel('Lift Coefficient C_L');
title('CAV-L Lift Coefficient versus Mach');
legend('Location','best');
grid on;

figure('Color','w');
hold on;

for k = 1:numel(alphaSelected)

    a = alphaSelected(k);

    CDcurve = 0.000753 .* a.^2 ...
        + 0.27 .* exp(-0.407 .* Mach) ...
        + 0.0442;

    plot(Mach, CDcurve, 'LineWidth', 1.8, ...
        'DisplayName', sprintf('\\alpha = %d deg', a));
end

xlabel('Mach Number');
ylabel('Drag Coefficient C_D');
title('CAV-L Drag Coefficient versus Mach');
legend('Location','best');
grid on;

%% 6. Numerical checks

assert(all(isfinite(CL(:))), ...
    'Nonfinite lift coefficients detected.');

assert(all(isfinite(CD(:))) && all(CD(:) > 0), ...
    'Invalid drag coefficients detected.');

fprintf('\n===== CAV-L Baseline Experiment =====\n');
fprintf('Mach range: %.1f to %.1f\n', ...
    min(Mach), max(Mach));

fprintf('AoA range: %.1f to %.1f deg\n', ...
    min(alphaDeg), max(alphaDeg));

fprintf('CL range: %.4f to %.4f\n', ...
    min(CL(:)), max(CL(:)));

fprintf('CD range: %.4f to %.4f\n', ...
    min(CD(:)), max(CD(:)));

fprintf('All baseline numerical checks PASSED.\n');
