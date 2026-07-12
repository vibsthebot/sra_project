classdef deepRLEnvironment < rl.env.MATLABEnvironment
    properties
    % Physical parameters -- wrist plant model, Eq. (2):
    %   J*thetaddot + 0.5*m*g*l*cos(theta) + tau_p = tau_t(t) + tau_v(t) + tau_control
    %   tau_p = k0*thetadot + k1*theta + k2*[exp(k3*theta) - 1]
        m  = 0.43      % effective hand mass [kg]
        l  = 0.18      % effective moment arm to hand CoM [m]
        g  = 9.8      % gravity [m/s^2]
        J  = 0.01     % wrist+hand inertia [kg*m^2]

        k0 = -0.4;   % linear elastic stiffness [N*m/rad]
        k1 = -0.2;    % damping [N*m*s/rad]

        k2 = 0.5      % nonlinear (soft-tissue stiffening) coefficient [N*m]
        k3 = -1.3       % nonlinear stiffening rate [1/rad]

        dt = 0.01       % RL step size (agent decision rate)
        TauMax = 0.6     % max assistive/control actuator torque to match max tremor magnitude
        %TauMax = 6     % max assistive/control actuator torque
        % TauMax set to max tremor generation torque (based on real human tremor torque)

    % RL state
        theta
        theta_dot
        ReferenceTrajectory   % desired clean trajectory theta_ref(t) -- ideally the
                              % voluntary-only ("no tremor") plant response, i.e.
                              % theta_notr(t) from the reference script, NOT an
                              % arbitrary sin(t) placeholder, so it's consistent
                              % with these same nonlinear dynamics.
        VoluntaryTorque       % tau_v(t): exogenous voluntary-motion torque, function handle
        TremorSignal          % tau_t(t): tremor disturbance torque, function handle
                              % (interpolant built on ITS OWN native sampling grid,
                              % e.g. 40 Hz -- do NOT resample/regenerate it on this
                              % env's fine 0.01 s grid, that spreads its energy out
                              % of the 4-8 Hz tremor band; see notes below)
        TrajectoryLength = 10;      % seconds
        TrajectorySampleRate = 40;  % Hz
        TremorMagnitude = 0.6;
        
        CurrentTime = 0
        StepCount = 0
        MaxSteps = 1000       % episode length
    end
    
    properties (Access = private)
        % Handles for live visualization
        FigHandle
        LineTheta
        LineRef
    end
    
    methods
        function this = deepRLEnvironment(p)
            tauMax = 0.6; 
            nObs = 4;   % [theta, theta_dot, theta_ref, theta_ref_dot]

            ObservationInfo = rlNumericSpec([nObs 1]);
            ObservationInfo.Name = 'observations';
            ObservationInfo.Description = 'theta, theta_dot, theta_ref, theta_ref_dot';

            % Bounds needed for TD3 'rescale-zero-one' normalization to work
            % theta, theta_dot, theta_ref, theta_ref_dot
            % angle movement restricted to +- 90 deg
            % tremor speed restricted to +- 14 rad/s
            ObservationInfo.LowerLimit = [-pi/2; -14; -pi/2; -14];
            ObservationInfo.UpperLimit = [pi/2; 14; pi/2; 14];

            ActionInfo = rlNumericSpec([1 1], 'LowerLimit', -tauMax, 'UpperLimit', tauMax);
            ActionInfo.Name = 'joint torque';

            this = this@rl.env.MATLABEnvironment(ObservationInfo, ActionInfo); % initializing the environment
            this.TauMax = tauMax;

            this.m = p.m; this.l = p.l; this.g = p.g; this.J = p.J;
            this.k0 = p.k0; this.k1 = p.k1; this.k2 = p.k2; this.k3 = p.k3;
        end

        function [nextObs, reward, isDone, info] = step(this, action)
            info = [];

        % Clip action to valid torque range (safety)
            tau_control = max(min(action, this.TauMax), -this.TauMax);
            
            % --- RK4 Integration Integration Method ---
            % x = [theta; theta_dot]
            x = [this.theta; this.theta_dot];
            h = this.dt;
            
            k_1 = this.wrist_dynamics(this.CurrentTime,       x,           tau_control);
            k_2 = this.wrist_dynamics(this.CurrentTime + h/2, x + (h/2)*k_1, tau_control);
            k_3 = this.wrist_dynamics(this.CurrentTime + h/2, x + (h/2)*k_2, tau_control);
            k_4 = this.wrist_dynamics(this.CurrentTime + h,   x + h*k_3,     tau_control);
            
            x_next = x + (h/6) * (k_1 + 2*k_2 + 2*k_3 + k_4);
            
            this.theta     = x_next(1);
            this.theta_dot = x_next(2);
            % -----------------------------------------
            
            % Update Reference Tracking States
            theta_ref = this.ReferenceTrajectory(this.CurrentTime);
            theta_ref_next = this.ReferenceTrajectory(this.CurrentTime + this.dt);
            theta_ref_dot = (theta_ref_next - theta_ref) / this.dt;

        % Exogenous torques evaluated at the continuous current time
        % (both are function handles/interpolants, matching how tau_v and
        % tau_t are defined in the wrist-plant reference script -- NOT
        % indexed by discrete step count)       
            % Update Live Plot
            this.updatePlot(theta_ref);

        % Advance time/step counters
            this.CurrentTime = this.CurrentTime + this.dt;
            this.StepCount = this.StepCount + 1;

        % Build next observation - input for agent's next decision
            nextObs = [this.theta; this.theta_dot; theta_ref; theta_ref_dot];

        % Reward: penalize tracking error and large control effort
        % computes how well the joint tracked the reference -
        % and converts into a reward signal
            e = theta_ref - this.theta;
            % ^^ tracking error = where the wrist should be based on reference - where it actually is due to tremor disturbance
            reward = -(10*e^2 + 0.001*tau_control^2); % penalizes agent for using max torques

        % Episode termination - tells training loop when to reset
            
            % Fail-safe check to prevent NaN/Inf reward crashes during agent exploration
            if isnan(reward) || isinf(reward)
                reward = -1000;
                isDone = true;
                return;
            end
            
            % Episode termination
            isDone = this.StepCount >= this.MaxSteps;
        end
        
        function initialObs = reset(this) 
            this.generateEpisodeSignals();
            this.theta = 0; 
            this.theta_dot = 0;
            this.CurrentTime = 0;
            this.StepCount = 0;
            theta_ref = this.ReferenceTrajectory(0); % computes reference trajectory at t=0
            theta_ref_next = this.ReferenceTrajectory(this.dt);
            theta_ref_dot = (theta_ref_next - theta_ref) / this.dt;
            
            % Clear the plot lines for the new episode
            if ~isempty(this.LineTheta) && isvalid(this.LineTheta)
                clearpoints(this.LineTheta);
                clearpoints(this.LineRef);
            end
            
            initialObs = [this.theta; this.theta_dot; theta_ref; theta_ref_dot]; 
        end
        
        % State derivative helper function (Matches structural layout of your script)
        function dState = wrist_dynamics(this, t, state, tau_control)
            th = state(1);
            thdot = state(2);
            
            % Protect exponential term from blowing up during wild policy actions
            exp_arg = max(min(this.k3 * th, 20), -20);
            tau_p = this.k1*thdot + this.k0*th + this.k2*(exp(exp_arg) - 1);
            
            % Fetch exogenous torques via continuous handles
            tau_v = this.VoluntaryTorque(t);
            tau_t = this.TremorSignal(t);
            
            thddot = (tau_control + tau_v + tau_t ...
                      - 0.5*this.m*this.g*this.l*cos(th) + tau_p) / this.J;
            dState = [thdot; thddot];
        end
        
        function generateEpisodeSignals(this)
            dtRef = 1/this.TrajectorySampleRate;
            t = (0:dtRef:this.TrajectoryLength)';
            
            theta_ref = generateWristTrajectory(t);
            p.m  = this.m;
            p.l  = this.l;
            p.g  = this.g;
            p.J  = this.J;
            p.k0 = this.k0;
            p.k1 = this.k1;
            p.k2 = this.k2;
            p.k3 = this.k3;
            [tau_v,~,~] = positionToTorque(t,theta_ref,p);
            
            tau_t = generateWristTremor(t,this.TremorMagnitude);
            
            this.ReferenceTrajectory = @(x) ...
                interp1(t,theta_ref,x,'pchip','extrap');
            this.VoluntaryTorque = @(x) ...
                interp1(t,tau_v,x,'pchip','extrap');
            this.TremorSignal = @(x) ...
                interp1(t,tau_t,x,'pchip','extrap');
        end
    end
    
    methods (Access = private)
        function updatePlot(this, theta_ref)
            % Initialize figure and animated lines if they don't exist
            if isempty(this.FigHandle) || ~isvalid(this.FigHandle)
                this.FigHandle = figure('Name', 'Real-Time Wrist Tracking', 'NumberTitle', 'off');
                ax = axes(this.FigHandle);
                this.LineTheta = animatedline(ax, 'Color', 'r', 'LineWidth', 1.5, 'DisplayName', 'Actual \theta');
                this.LineRef   = animatedline(ax, 'Color', 'b', 'LineStyle', '--', 'LineWidth', 1.5, 'DisplayName', 'Reference \theta_{ref}');
                xlabel(ax, 'Time (s)');
                ylabel(ax, 'Angle (rad)');
                title(ax, 'Trajectory Tracking Status');
                legend(ax, 'Location', 'northwest');
                grid(ax, 'on');
            end
            
            % Append current data points
            addpoints(this.LineTheta, this.CurrentTime, this.theta);
            addpoints(this.LineRef, this.CurrentTime, theta_ref);
            
            % Refresh the screen efficiently
            drawnow limitrate;
        end
    end
end