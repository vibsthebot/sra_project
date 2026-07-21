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

        dt = 1/40       % RL step size (agent decision rate)
        TauMax = 0.3     % max assistive/control actuator torque to match max tremor magnitude

    % RL state
        theta
        theta_dot
        ReferenceTrajectory
        VoluntaryTorque
        TremorSignal
        OpenLoopTrajectory
        TrajectoryLength = 10;
        TrajectorySampleRate = 40;
        TremorMagnitude = 0.6;
        WTp = 50; 
        WTrack    = 25
        WSuppress = 5
        WEffort   = 0.5
        WSmooth   = 1
        SuppressEps = 0.02
        WInaction = 1
        

        PrevAction = 0

        PlotPauseSeconds = 0

        CurrentTime = 0   % kept for plotting/logging only -- NOT used for dynamics/reward
        StepCount = 0
        MaxSteps = 40 * 10

        % TEMP: set true to force tau_control = 0 for open-loop baseline
        % testing. Leave false for real training.
        ForceZeroControl = false

        theta_ref_fixed
        tau_t_fixed
        tau_v_fixed
        CurriculumStage = 3;
        
    end
    
    properties (Access = private)
        FigHandle
        LineTheta
        LineRef
        LineOpenLoop

        FigHandleTorque
        LineTremorTorque
        LineControlTorque
        LineNetTorque
    end
    
    methods
        function this = deepRLEnvironment(p)
            tauMax = 0.3; 
            nObs = 4;

            ObservationInfo = rlNumericSpec([nObs 1]);
            ObservationInfo.Name = 'observations';
            ObservationInfo.Description = 'theta, theta_dot, theta_ref, theta_ref_dot';

            ObservationInfo.LowerLimit = [-pi/2 - pi/4; -14; -pi/2 - pi/4; -14];
            ObservationInfo.UpperLimit = [pi/2 + pi/4; 14; pi/2 + pi/4; 14];

            ActionInfo = rlNumericSpec([1 1], 'LowerLimit', -tauMax, 'UpperLimit', tauMax);
            ActionInfo.Name = 'joint torque';

            this = this@rl.env.MATLABEnvironment(ObservationInfo, ActionInfo);
            this.TauMax = tauMax;
            
            t = (0:this.dt:this.TrajectoryLength)';
            this.m = p.m; this.l = p.l; this.g = p.g; this.J = p.J;
            this.k0 = p.k0; this.k1 = p.k1; this.k2 = p.k2; this.k3 = p.k3;
            rng(1);
            this.theta_ref_fixed = generateWristTrajectory(t);
            this.tau_t_fixed = generateWristTremor(t,this.TremorMagnitude);
        end

        function [nextObs, reward, isDone, info] = step(this, action)
            info = [];

            % --- Exact grid times ---
            % t_now:  time at the START of this integration step (state
            %         held in this.theta/this.theta_dot going in)
            % t_next: time at the END of this integration step -- this is
            %         when this.theta actually "lives" after RK4 below.
            % Using StepCount*dt (not accumulated CurrentTime) avoids
            % floating-point drift building up over hundreds of steps.
            t_now  = this.StepCount * this.dt;
            t_next = (this.StepCount + 1) * this.dt;
            theta_openloop = this.OpenLoopTrajectory(t_next);
            tau_t_now      = this.TremorSignal(t_now);
            tau_v_now = this.VoluntaryTorque(t_now);
            
            % Clip action to valid torque range (safety)
            tau_control = max(min(action, this.TauMax), -this.TauMax);
            if this.ForceZeroControl
                tau_control = 0;   % TEMP: open-loop baseline test
            end

            % --- RK4 Integration ---
            x = [this.theta; this.theta_dot];
            h = this.dt;
            
            k_1 = this.wrist_dynamics(t_now,         x,             tau_control, tau_t_now, tau_v_now);
            k_2 = this.wrist_dynamics(t_now + h/2,   x + (h/2)*k_1, tau_control, tau_t_now, tau_v_now);
            k_3 = this.wrist_dynamics(t_now + h/2,   x + (h/2)*k_2, tau_control, tau_t_now, tau_v_now);
            k_4 = this.wrist_dynamics(t_now + h,     x + h*k_3,     tau_control, tau_t_now, tau_v_now);            
            x_next = x + (h/6) * (k_1 + 2*k_2 + 2*k_3 + k_4);
            
            this.theta     = x_next(1);   % this is the state AT t_next
            this.theta_dot = x_next(2);
            % -----------------------------------------
            
            % Reference / open-loop / tremor signals -- evaluated at
            % t_next, matching what this.theta actually represents AFTER
            % integration. Evaluating these at t_now instead (as the
            % original code did) compares "where the wrist is now" against
            % "where the reference was one step ago" -- a full-dt (25 ms)
            % phase offset. With a 4-8 Hz tremor band, 25 ms is 10-20% of
            % a full tremor cycle, which was enough to make the
            % suppression-ratio reward swing sharply negative even under
            % a true zero-control baseline where nothing should actually
            % be diverging.
            theta_ref      = this.ReferenceTrajectory(t_next);
            theta_ref_next = this.ReferenceTrajectory(t_next + this.dt);
            theta_ref_dot  = (theta_ref_next - theta_ref) / this.dt;

            

            % Update Live Plots
            this.updatePlot(theta_ref, theta_openloop);
            this.updateTorquePlot(tau_t_now, tau_control);

            % Advance time/step counters
            this.CurrentTime = t_next;
            this.StepCount = this.StepCount + 1;

            % Build next observation
            nextObs = [this.theta; this.theta_dot; theta_ref; theta_ref_dot];

            % --- Reward terms ---
            e = theta_ref - this.theta;
            % suppression_ratio = 1 - abs(ctrl_dev) / (abs(raw_dev) + this.SuppressEps);
            %r_suppress = max(min(suppression_ratio, 1), -1);
            r_track = -e^2;

            raw_dev  = theta_openloop - theta_ref;
            ctrl_dev = this.theta     - theta_ref;
            % suppression_ratio = 1 - abs(ctrl_dev) / (abs(raw_dev) + this.SuppressEps);
            %r_suppress = max(min(suppression_ratio, 1), -1);
            r_suppress = abs(raw_dev) - abs(ctrl_dev);
            r_effort = -(tau_control / this.TauMax)^2;
            r_torque = -abs(tau_control + tau_t_now);
            % Episode termination - tells training loop when to reset
            action_delta = tau_control - this.PrevAction;
            r_smooth = -(action_delta / (2*this.TauMax))^2;
            tau_target = -tau_t_now;
            r_mirror = -(tau_control - tau_target)^2;

            % Fail-safe check to prevent NaN/Inf reward crashes during agent exploration
            % Define a small threshold around zero where you consider the agent "inactive"
            inaction_threshold = 0.05; 
            
            if abs(tau_control) < inaction_threshold
                % Assign a penalty for choosing to do nothing
                r_inaction = -1.0; 
            else
                r_inaction = 0.0;
            end
            
            % Add a weight property (e.g., this.WInaction = 10)
            reward = (this.WTrack*r_track + this.WSuppress*r_suppress ...
                  + this.WEffort*r_effort + this.WSmooth*r_smooth ...
                  + this.WTp*r_mirror + this.WInaction*r_inaction) / 10000;           
            

            this.PrevAction = tau_control;

            % Fail-safe check to prevent NaN/Inf reward crashes
            if isnan(reward) || isinf(reward)
                reward = -1000/100;
                isDone = true;
                return;
            end
            
            % Episode termination
            isOutOfBounds = abs(this.theta) > (pi/2+pi/4) || abs(this.theta_dot) > 14;
            isTimeUp = this.StepCount >= this.MaxSteps;
            isDone = isOutOfBounds || isTimeUp;
            
            if isOutOfBounds
                reward = reward - 5000/100; 
            end
        end
        
        function initialObs = reset(this, epSeed) 
            if ~isempty(this.LineTheta) && isvalid(this.LineTheta)
                drawnow;
                pause(this.PlotPauseSeconds);
            end
            if nargin > 1
                this.generateEpisodeSignals(epSeed);
            else
                this.generateEpisodeSignals();
            end
            this.theta = 0; 
            this.theta_dot = 0;
            this.CurrentTime = 0;
            this.StepCount = 0;
            this.PrevAction = 0;

            % Initial observation is at t=0, before any step has been
            % taken, so it's the one place theta_ref is still correctly
            % evaluated at t_now (=0) rather than t_next.
            theta_ref = this.ReferenceTrajectory(0);
            theta_ref_next = this.ReferenceTrajectory(this.dt);
            theta_ref_dot = (theta_ref_next - theta_ref) / this.dt;
            
            if ~isempty(this.LineTheta) && isvalid(this.LineTheta)
                clearpoints(this.LineTheta);
                clearpoints(this.LineRef);
                clearpoints(this.LineOpenLoop);
            end
            if ~isempty(this.LineTremorTorque) && isvalid(this.LineTremorTorque)
                clearpoints(this.LineTremorTorque);
                clearpoints(this.LineControlTorque);
                clearpoints(this.LineNetTorque);
            end
            
            initialObs = [this.theta; this.theta_dot; theta_ref; theta_ref_dot]; 
        end
        
        function dState = wrist_dynamics(this, ~, state, tau_control, tau_t_step, tau_v_step)
            th = state(1);
            thdot = state(2);
            
            exp_arg = max(min(this.k3 * th, 20), -20);
            tau_p = this.k1*thdot + this.k0*th + this.k2*(exp(exp_arg) - 1);
            
            % SYSTEM IS NOW STATIC: All driving torques are fixed for this dt interval
            thddot = (tau_control + tau_v_step + tau_t_step ...
                      - 0.5*this.m*this.g*this.l*cos(th) + tau_p) / this.J;
            dState = [thdot; thddot];
        end
        
        function generateEpisodeSignals(this, epSeed)
            if nargin > 1
                rng(epSeed);
            end
            dtRef = this.dt;
            t = (0:dtRef:this.TrajectoryLength)';
            
            p.m  = this.m;
            p.l  = this.l;
            p.g  = this.g;
            p.J  = this.J;
            p.k0 = this.k0;
            p.k1 = this.k1;
            p.k2 = this.k2;
            p.k3 = this.k3;
            %theta_ref = generateWristTrajectory(t);
            %[tau_v,~,~] = positionToTorque(t,theta_ref,p);
            
            tau_t = generateWristTremor(t,this.TremorMagnitude);
            switch this.CurriculumStage
                case 1
                    theta_ref = this.theta_ref_fixed;
                    tau_t = this.tau_t_fixed;
                case 2
                    theta_ref = this.theta_ref_fixed;
                    tau_t = generateWristTremor(t, this.TremorMagnitude * (0.5 + rand()));  % vary magnitude too, or vary seed/phase
                case 3
                    theta_ref = generateWristTrajectory(t, epSeed);
                    tau_t = generateWristTremor(t, this.TremorMagnitude);
            end
            [tau_v,~,~] = positionToTorque(t,theta_ref,p);

            this.ReferenceTrajectory = @(x) ...
                interp1(t,theta_ref,x,'pchip','extrap');
            this.VoluntaryTorque = @(x) ...
                interp1(t,tau_v,x,'pchip','extrap');
            this.TremorSignal = @(x) ...
                interp1(t,tau_t,x,'pchip','extrap');

            this.generateOpenLoopTrajectory();
        end

        function generateOpenLoopTrajectory(this)
            h = this.dt;
            tFine = (0:h:this.TrajectoryLength)';
            nSteps = length(tFine);
            
            theta_ol = zeros(nSteps,1);
            x = [0; 0];
            theta_ol(1) = x(1);
            
            for i = 1:nSteps-1
                tt = tFine(i);
                
                % Fetch the static snapshots for this baseline grid point
                tau_t_step = this.TremorSignal(tt);
                tau_v_step = this.VoluntaryTorque(tt);
                
                % Pass all 5 required arguments
                k_1 = this.wrist_dynamics(tt,       x,             0, tau_t_step, tau_v_step);
                k_2 = this.wrist_dynamics(tt + h/2, x + (h/2)*k_1, 0, tau_t_step, tau_v_step);
                k_3 = this.wrist_dynamics(tt + h/2, x + (h/2)*k_2, 0, tau_t_step, tau_v_step);
                k_4 = this.wrist_dynamics(tt + h,   x + h*k_3,     0, tau_t_step, tau_v_step);
                
                x = x + (h/6) * (k_1 + 2*k_2 + 2*k_3 + k_4);
                theta_ol(i+1) = x(1);
            end
            
            this.OpenLoopTrajectory = @(x) ...
                interp1(tFine, theta_ol, x, 'pchip', 'extrap');
        end
    end
    
    methods (Access = private)
        function updatePlot(this, theta_ref, theta_openloop)
            if isempty(this.FigHandle) || ~isvalid(this.FigHandle)
                this.FigHandle = figure('Name', 'Real-Time Wrist Tracking', 'NumberTitle', 'off');
                ax = axes(this.FigHandle);
                
                this.LineRef      = animatedline(ax, 'Color', 'b', 'LineStyle', '-', 'LineWidth', 2, 'DisplayName', 'Reference \theta_{ref} (voluntary only)');
                this.LineTheta    = animatedline(ax, 'Color', 'r', 'LineWidth', 2, 'DisplayName', 'Actual \theta');
                %this.LineOpenLoop = animatedline(ax, 'Color',  [1 0.5 0], 'LineStyle', '-', 'LineWidth', 2, 'DisplayName', 'Open-loop \theta (voluntary+tremor, no control)');
                xlabel(ax, 'Time (s)');
                ylabel(ax, 'Angle (rad)');
                title(ax, 'Trajectory Tracking Status');
                legend(ax, 'Location', 'northwest');
                grid(ax, 'on');
            end
            
            
            addpoints(this.LineRef, this.CurrentTime, theta_ref);
            addpoints(this.LineTheta, this.CurrentTime, this.theta);
            %addpoints(this.LineOpenLoop, this.CurrentTime, theta_openloop);
            
            drawnow limitrate;
        end

        function updateTorquePlot(this, tau_t_now, tau_control)
            if isempty(this.FigHandleTorque) || ~isvalid(this.FigHandleTorque)
                this.FigHandleTorque = figure('Name', 'Tremor Torque vs RL Control Torque', 'NumberTitle', 'off');
                ax2 = axes(this.FigHandleTorque);
                this.LineTremorTorque  = animatedline(ax2, 'Color', [0.85 0.33 0.10], 'LineWidth', 1.5, 'DisplayName', 'Tremor torque \tau_t');
                this.LineControlTorque = animatedline(ax2, 'Color', [0 0.45 0.74], 'LineWidth', 1.5, 'DisplayName', 'RL control torque \tau_{control}');
                this.LineNetTorque = animatedline(ax2, 'Color', [0 0 0], 'LineWidth', 2, 'DisplayName', 'Net Torque \tau_{net}');
                xlabel(ax2, 'Time (s)');
                ylabel(ax2, 'Torque (N\cdotm)');
                title(ax2, 'Tremor Disturbance vs RL Agent Output');
                legend(ax2, 'Location', 'northwest');
                grid(ax2, 'on');
            end

            addpoints(this.LineTremorTorque, this.CurrentTime, tau_t_now);
            addpoints(this.LineControlTorque, this.CurrentTime, tau_control);
            addpoints(this.LineNetTorque, this.CurrentTime, tau_control + tau_t_now);
            drawnow limitrate;
        end
    end
end