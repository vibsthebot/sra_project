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
        TauMax = 1.5     % max assistive/control actuator torque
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
        CurrentTime = 0
        StepCount = 0
        MaxSteps = 1000       % episode length
    end
    methods
        function this = deepRLEnvironment()
            tauMax = 1.5; % changed from 50 to 1.5 to be accurate to human tremors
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
            tau_v = this.VoluntaryTorque(this.CurrentTime);
            tau_t = this.TremorSignal(this.CurrentTime);

        % Wrist plant dynamics, Eq. (2):
        %   J*thetaddot + 0.5*m*g*l*cos(theta) + tau_p = tau_t + tau_v + tau_control
        %   tau_p = k1*thetadot + k0*theta + k2*(exp(k3*theta) - 1)
            tau_p = this.k1*this.theta_dot + this.k0*this.theta ...
                    + this.k2*(exp(this.k3*this.theta) - 1);

            theta_ddot = (tau_control + tau_v + tau_t ...
                          - 0.5*this.m*this.g*this.l*cos(this.theta) + tau_p) / this.J;

            this.theta_dot = this.theta_dot + theta_ddot*this.dt;
            this.theta = this.theta + this.theta_dot*this.dt;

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
            reward = -abs(e) - 0.01*abs(tau_control); % penalizes agent for using max torques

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

        function initialObs = reset(this) % reset function called at start of every episode
            this.theta = 0; % state variables reset to 0
            this.theta_dot = 0;
            this.CurrentTime = 0;
            this.StepCount = 0;
            theta_ref = this.ReferenceTrajectory(0); % computes reference trajectory at t=0
            theta_ref_next = this.ReferenceTrajectory(this.dt);
            theta_ref_dot = (theta_ref_next - theta_ref) / this.dt;
            initialObs = [this.theta; this.theta_dot; theta_ref; theta_ref_dot]; % returns first observation for the agent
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
    end
end