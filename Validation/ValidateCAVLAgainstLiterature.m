% ValidateCAVLAgainstLiterature.m
% Compare Duan et al. (2010) CAV-L Eqs. (4)-(5) with their
% Appendix Table 3 (published tabular aerodynamic database).
% Put AerodynamicsDuanCAVLModel.m on the MATLAB path before running.
% This tests agreement with published tabular data, NOT flight validation.
clear; clc; close all;

MachValues = [3.5 5 8 15 20 23];
AoAValuesDeg = [10 15 20];
% Each row corresponds to AoAValuesDeg; each column to MachValues.
CLreference = [ ...
    0.3401 0.3264 0.3108 0.2856 0.2760 0.2739; ...
    0.5786 0.5358 0.4883 0.4491 0.4349 0.4319; ...
    0.7975 0.7291 0.6713 0.6137 0.5975 0.5966];
CDreference = [ ...
    0.1838 0.1483 0.1295 0.1226 0.1210 0.1217; ...
    0.2691 0.2505 0.2308 0.2178 0.2150 0.2159; ...
    0.4197 0.3861 0.3599 0.3388 0.3370 0.3409];

CLmodel = zeros(size(CLreference));
CDmodel = zeros(size(CDreference));
for i = 1:numel(AoAValuesDeg)
    for j = 1:numel(MachValues)
        aero = AerodynamicsDuanCAVLModel.calculate( ...
            MachValues(j), deg2rad(AoAValuesDeg(i)), 0, 1);
        CLmodel(i,j) = aero.CL;
        CDmodel(i,j) = aero.CD;
    end
end

CLabsoluteError = abs(CLmodel - CLreference);
CDabsoluteError = abs(CDmodel - CDreference);
CLrelativeError = 100 * CLabsoluteError ./ abs(CLreference);
CDrelativeError = 100 * CDabsoluteError ./ abs(CDreference);

fprintf('\n===== CAV-L Literature Database Comparison =====\n');
fprintf('Source: Duan et al. (2010), Eqs. (4)-(5), Appendix Table 3\n');
fprintf(' AoA  Mach   CL(table) CL(model) CL err(%%)  CD(table) CD(model) CD err(%%)\n');
for i = 1:numel(AoAValuesDeg)
    for j = 1:numel(MachValues)
        fprintf('%4.0f %5.1f    %7.4f   %7.4f   %7.2f    %7.4f   %7.4f   %7.2f\n', ...
            AoAValuesDeg(i), MachValues(j), CLreference(i,j), CLmodel(i,j), ...
            CLrelativeError(i,j), CDreference(i,j), CDmodel(i,j), CDrelativeError(i,j));
    end
end

fprintf('\n--- Fit errors across %d tabulated operating points ---\n', numel(CLreference));
fprintf('CL: mean relative error = %.2f%%; max relative error = %.2f%%; max absolute error = %.4f\n', ...
    mean(CLrelativeError(:)), max(CLrelativeError(:)), max(CLabsoluteError(:)));
fprintf('CD: mean relative error = %.2f%%; max relative error = %.2f%%; max absolute error = %.4f\n', ...
    mean(CDrelativeError(:)), max(CDrelativeError(:)), max(CDabsoluteError(:)));
fprintf('\nPaper Table 2 reports CAV-L mean relative errors of 3.92%% (CL) and 1.74%% (CD).\n');
fprintf('Minor differences may reflect the authors'' fitting/error aggregation and rounding.\n');

figure('Name','Duan CAV-L published database comparison');
subplot(1,2,1); hold on;
for i = 1:numel(AoAValuesDeg)
    plot(MachValues, CLreference(i,:), 'o-', 'DisplayName', sprintf('Table, AoA %g deg',AoAValuesDeg(i)));
    plot(MachValues, CLmodel(i,:), '--', 'DisplayName', sprintf('Fit, AoA %g deg',AoAValuesDeg(i)));
end
xlabel('Mach number'); ylabel('C_L'); title('Lift coefficient'); grid on; legend('Location','best');
subplot(1,2,2); hold on;
for i = 1:numel(AoAValuesDeg)
    plot(MachValues, CDreference(i,:), 'o-', 'DisplayName', sprintf('Table, AoA %g deg',AoAValuesDeg(i)));
    plot(MachValues, CDmodel(i,:), '--', 'DisplayName', sprintf('Fit, AoA %g deg',AoAValuesDeg(i)));
end
xlabel('Mach number'); ylabel('C_D'); title('Drag coefficient'); grid on; legend('Location','best');
