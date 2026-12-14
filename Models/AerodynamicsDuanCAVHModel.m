classdef AerodynamicsDuanCAVHModel
    % CAV-H fitted aerodynamic coefficients from Duan et al. (2010),
    % "Aerodynamic Coefficients Models of Hypersonic Vehicle Based on
    % Aero Database", Section III-C, Eqs. (6)-(7).
    % Alpha input: radians; published polynomial uses degrees.
    % Validated against published Table 4 at alpha=10,15,20 degrees
    % and Mach=3.5,5,8,10,15,20,23. Avoid extrapolation.
    methods (Static)
        function aero = calculate(Mach, alpha, dynamicPressure, referenceArea)
            validateattributes(Mach,{'numeric'},{'real','finite','scalar','positive'});
            validateattributes(alpha,{'numeric'},{'real','finite','scalar'});
            validateattributes(dynamicPressure,{'numeric'},{'real','finite','scalar','nonnegative'});
            validateattributes(referenceArea,{'numeric'},{'real','finite','scalar','positive'});
            alphaDeg = rad2deg(alpha);
            CL = 0.0513*alphaDeg + 0.2945*exp(-0.1028*Mach) - 0.2317;
            CD = 7.24e-4*alphaDeg^2 + 0.406*exp(-0.323*Mach) + 0.024;
            aero = struct('Mach',Mach,'alpha',alpha,'alphaDegrees',alphaDeg, ...
                'CL',CL,'CD',CD,'LoverD',CL/CD, ...
                'Lift',dynamicPressure*referenceArea*CL, ...
                'Drag',dynamicPressure*referenceArea*CD, ...
                'source','Duan et al. (2010), CAV-H, Eqs. (6)-(7)');
        end
    end
end
