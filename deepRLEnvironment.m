classdef deepRLEnvironment < rl.env.MATLABEnvironment
    properties
    % Physical parameters (fill in the actual values)
        I = 0.05          % moment of inertia of the joint/link
        b = 0.1          % damping coefficient
        K = 1.0          % <-- ADDED: joint stiffness (placeholder value)
        dt = 0.01       % simulation timestep
        TauMax = 50     % max actuator torque
    % RL state
        theta
        theta_dot
        ReferenceTrajectory   % function handle or data, e.g. theta_base(t)
        TremorSignal          % vector or function of tremor disturbance
        CurrentTime = 0
        StepCount = 0
        MaxSteps = 1000       % episode length
    end
    methods
        function this = deepRLEnvironment()
            tauMax = 50;
            nObs = 4;   % [theta, theta_dot, theta_ref, theta_ref_dot]

            ObservationInfo = rlNumericSpec([nObs 1]);
            ObservationInfo.Name = 'observations';
            ObservationInfo.Description = 'theta, theta_dot, theta_ref, theta_ref_dot';

            % adjust (put our real values in) following 2 lines in order for normalization in Agent file to work
            % ObservationInfo.LowerLimit = [-pi; -10; -pi; -10];
            % ObservationInfo.UpperLimit = [pi; 10; pi; 10];

            ActionInfo = rlNumericSpec([1 1], 'LowerLimit', -tauMax, 'UpperLimit', tauMax);
            ActionInfo.Name = 'joint torque';

            this = this@rl.env.MATLABEnvironment(ObservationInfo, ActionInfo); % initializing the environment
            this.TauMax = tauMax;
        end

        function [nextObs, reward, isDone, info] = step(this, action) % step function called every timestep - takes in the torque (action) and outputs the 4 things
            info = [];
        % Clip action to valid torque range (safety) - so agent doesn't
        % exceed the torque limit
            tau_control = max(min(action, this.TauMax), -this.TauMax);

        % Reference trajectory at current time to estimate
        % desired velocity
            theta_ref = this.ReferenceTrajectory(this.CurrentTime);
            theta_ref_next = this.ReferenceTrajectory(this.CurrentTime + this.dt);
            theta_ref_dot = (theta_ref_next - theta_ref) / this.dt;

        % gets the tremor disturbance torque at the current step
            tau_tremor = this.TremorSignal(this.StepCount + 1);

        % Dynamics (now includes stiffness term K, matching I*q_ddot + D*q_dot + K*q = tau)
            theta_ddot = (tau_control + tau_tremor - this.b*this.theta_dot - this.K*this.theta) / this.I;   % <-- CHANGED: added -this.K*this.theta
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
            reward = -abs(e) - 0.01*abs(tau_control); % penalizes agent for using max torques

        % Episode termination - tells training loop when to reset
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
    end
end