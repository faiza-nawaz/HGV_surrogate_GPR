classdef SimulationConfig
    % Basic configuration for the developing HGV simulation.
    % Values are illustrative, not validated vehicle parameters.

    properties
        % Simulation settings
        dt = 0.01
        tFinal = 60

        % Illustrative vehicle properties
        mass = 1000
        S = 10
        b = 5
        c = 2

        % Initial flight conditions
        initialAltitude = 30000
        initialSpeed = 1700

        % Initial attitude (rad)
        initialRoll = 0
        initialPitch = 0
        initialYaw = 0

        % Initial body angular rates (rad/s)
        initialP = 0
        initialQ = 0
        initialR = 0

        % Temporary aerodynamic coefficients
        CL0 = 0.20
        CLalpha = 4.5
        CD0 = 0.08
        CDalpha = 0.30

        % Standard gravity (m/s^2)
        g0 = 9.80665
        % Synthetic terrain settings
        terrainEnabled = true
        terrainReferenceElevation = 0
    end
end