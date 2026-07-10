function [tau_total, thetadot, thetaddot] = positionToTorque(t, theta, p)
    % POSITIONTOTORQUE Inverse dynamics for the 1-DOF wrist plant.
    %
    %   tau_total = positionToTorque(t, theta, p) takes a time vector t and
    %   a corresponding angle vector theta (RADIANS), and returns the total
    %   torque (tau_v + tau_t) required to produce that trajectory under the
    %   wrist plant model:
    %
    %       J*thetaddot + 0.5*m*g*l*cos(theta) + tau_p = tau_total
    %       tau_p = k0*thetadot + k1*theta + k2*(exp(k3*theta) - 1)
    %
    %   INPUT
    %       t      - time vector (must be monotonically increasing)
    %       theta  - angle vector, same size as t, IN RADIANS
    %       p      - struct with fields m, l, g, J, k0, k1, k2, k3
    %
    %   OUTPUT
    %       tau_total - total torque vector required to produce theta(t)
    %       thetadot  - estimated angular velocity (rad/s)
    %       thetaddot - estimated angular acceleration (rad/s^2)
    %
    %   NOTE: Differentiating noisy/random position data amplifies noise a
    %   lot in the acceleration term. If theta came from something like
    %   randomWristTrajectory (piecewise pchip through random waypoints),
    %   consider smoothing theta first (e.g. smoothdata) before
    %   differentiating, especially if you generated it directly in degrees
    %   and only converted afterward.
    
    t = t(:);
    theta = theta(:);
    
    if ~issorted(t)
        error('positionToTorque:tOrder', 't must be monotonically increasing.');
    end
    
    % Numerical differentiation (central differences, non-uniform safe)
    thetadot  = gradient(theta, t);
    thetaddot = gradient(thetadot, t);
    
    % Nonlinear stiffness / damping torque term
    tau_p = p.k0*thetadot + p.k1*theta + p.k2*(exp(p.k3*theta) - 1);
    
    % Solve Eq. 2 for total applied torque
    tau_total = p.J*thetaddot + 0.5*p.m*p.g*p.l*cos(theta) + tau_p;
end