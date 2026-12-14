% Validate CAV-H fitted equations against Duan et al. (2010), Table 4.
% This is coefficient/database validation, NOT flight or CFD validation.
clear; clc; close all;

Machs = [3.5 5 8 10 15 20 23];
alphaDegs = [10 15 20];
% Each row corresponds to AoA = 10, 15, 20 deg; columns follow Machs.
CLtable = [0.4500 0.4250 0.4000 0.3800 0.3700 0.3600 0.3500;
           0.7400 0.7000 0.6700 0.6300 0.6000 0.5700 0.5570;
           1.0500 1.0000 0.9500 0.9000 0.8500 0.8000 0.7800];
CDtable = [0.2045 0.1700 0.1290 0.1090 0.1090 0.1090 0.1090;
           0.2960 0.2630 0.2240 0.1970 0.1950 0.1920 0.1920;
           0.4770 0.4230 0.3540 0.3100 0.3050 0.3000 0.3000];

CLmodel = zeros(size(CLtable)); CDmodel = zeros(size(CDtable));
fprintf('===== CAV-H Literature Database Comparison =====\n');
fprintf('Source: Duan et al. (2010), Eqs. (6)-(7), Appendix Table 4\n');
fprintf(' AoA  Mach   CL(table) CL(model) CL err(%%)  CD(table) CD(model) CD err(%%)\n');
for i = 1:numel(alphaDegs)
    for j = 1:numel(Machs)
        a = AerodynamicsDuanCAVHModel.calculate(Machs(j),deg2rad(alphaDegs(i)),0,1);
        CLmodel(i,j) = a.CL;
        CDmodel(i,j) = a.CD;
        clErr = 100*abs(a.CL-CLtable(i,j))/abs(CLtable(i,j));
        cdErr = 100*abs(a.CD-CDtable(i,j))/abs(CDtable(i,j));
        fprintf('%4.0f %5.1f   %8.4f %8.4f %9.2f   %8.4f %8.4f %9.2f\n', ...
            alphaDegs(i),Machs(j),CLtable(i,j),a.CL,clErr,CDtable(i,j),a.CD,cdErr);
    end
end
CLerr = 100*abs(CLmodel-CLtable)./abs(CLtable);
CDerr = 100*abs(CDmodel-CDtable)./abs(CDtable);
fprintf('\n--- Fit errors across %d tabulated operating points ---\n',numel(CLtable));
fprintf('CL: mean relative error = %.2f%%; max relative error = %.2f%%; max absolute error = %.4f\n', ...
    mean(CLerr(:)),max(CLerr(:)),max(abs(CLmodel(:)-CLtable(:))));
fprintf('CD: mean relative error = %.2f%%; max relative error = %.2f%%; max absolute error = %.4f\n', ...
    mean(CDerr(:)),max(CDerr(:)),max(abs(CDmodel(:)-CDtable(:))));
fprintf('Paper Table 2 reports CAV-H mean relative errors of 4.01%% (CL) and 5.09%% (CD).\n');

figure('Name','Duan CAV-H: literature vs fitted coefficients');
for i = 1:numel(alphaDegs)
    subplot(1,2,1); hold on;
    plot(Machs,CLtable(i,:),'-o','DisplayName',sprintf('Table, %g deg',alphaDegs(i)));
    plot(Machs,CLmodel(i,:),'--x','DisplayName',sprintf('Fit, %g deg',alphaDegs(i)));
    subplot(1,2,2); hold on;
    plot(Machs,CDtable(i,:),'-o','DisplayName',sprintf('Table, %g deg',alphaDegs(i)));
    plot(Machs,CDmodel(i,:),'--x','DisplayName',sprintf('Fit, %g deg',alphaDegs(i)));
end
subplot(1,2,1); xlabel('Mach'); ylabel('C_L'); title('Lift coefficient'); grid on; legend('Location','best');
subplot(1,2,2); xlabel('Mach'); ylabel('C_D'); title('Drag coefficient'); grid on; legend('Location','best');
sgtitle('Duan et al. (2010) CAV-H: published database vs fitted equations');
