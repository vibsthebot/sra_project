function [tau_total, thetadot, thetaddot] = positionToTorque(t, theta, p)
    % POSITIONTOTORQUE Inverse dynamics for the 1-DOF wrist plant.
    %
    %   tau_total = positionToTorque(t, theta, p) takes a time vector t and
    %   a corresponding angle vector theta (RADIANS), and returns the total
    %   torque (tau_v + tau_t) required to produce that trajectory under the
    %   wrist plant model:
    %
    %       J*thetaddot + 0.5*m*g*l*cos(theta) + tau_p = tau_total
    %       tau_p = k0*theta + k1*thetadot + k2*(exp(k3*theta) - 1)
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
        toplot = false;
    if (nargin < 1)
            t = 0:1/40:10;
            theta = generateWristTrajectory();
            p.m = 0.43; p.l = 0.18; p.g = 9.8; p.J = 0.01;
            p.k0 = -0.4; p.k1 = -0.2; p.k2 = 0.5; p.k3 = -1.3;
            toplot = true;
    end
        t = t(:);
        theta = theta(:);
    if ~issorted(t)
            error('positionToTorque:tOrder', 't must be monotonically increasing.');
    end
    % Numerical differentiation (central differences, non-uniform safe)
        thetadot  = gradient(theta, t);
        thetaddot = gradient(thetadot, t);
    % Nonlinear stiffness / damping torque term
        tau_p = p.k0*theta + p.k1*thetadot + p.k2*(exp(p.k3*theta) - 1);
    % Solve Eq. 2 for total applied torque
        tau_total = p.J*thetaddot + 0.5*p.m*p.g*p.l*cos(theta) - tau_p;
    
    if toplot == true
            figure(2); clf;
            set(gcf, 'Units', 'pixels', 'Position', [100 100 800 450], 'Color', 'w');
    
            plot(t, tau_total, 'LineWidth', 2.5, 'Color', [0.49 0.18 0.56]);
    
            grid on;
            box off;
            ax = gca;
            ax.FontSize = 14;
            ax.LineWidth = 1.2;
            ax.TickDir = 'out';
            ax.Units = 'normalized';
            ax.Position = [0.12 0.15 0.80 0.75];  % consistent margin on all sides
    
            xlabel('Time (s)', 'FontSize', 16);
            ylabel('\tau_{total} (N\cdotm)', 'FontSize', 16);
            title('Required Wrist Torque', 'FontSize', 18, 'FontWeight', 'normal');
    
            xlim([t(1) t(end)]);
    
            exportgraphics(gcf, 'graphs/wristTorque.png', 'Resolution', 300, 'Padding', 'figure');
    end
end