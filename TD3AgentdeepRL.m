%% TD3 AGENT (Stabilized for Behavioral Cloning Fine-Tuning)
function agent = TD3AgentdeepRL(env)
    obsInfo = getObservationInfo(env);
    actInfo = getActionInfo(env);
    
    % --- Total training budget ---
    totalEpisodes = 500;
    stepsPerEpisode = 400;
    totalSteps = totalEpisodes * stepsPerEpisode;   % 200,000
    
    % --- Pure Feedforward Initialization ---
    agtInitOpts = rlAgentInitializationOptions(NumHiddenUnit=256, UseRNN=false);
    agtInitOpts.Normalization = 'rescale-zero-one';
    
    agentOpts = rlTD3AgentOptions();
    tauMax = actInfo.UpperLimit;
    
    % --- Tight Exploration Noise Schedule ---
    % Drastically lowered from 0.3 to preserve precise phase alignment
    targetFractionRemaining = 0.15;
    decayHorizon = 0.75 * totalSteps;
    varianceDecayRate = -log(targetFractionRemaining) / decayHorizon;
    
    agentOpts.ExplorationModel.Variance = 0.05 * tauMax; 
    agentOpts.ExplorationModel.VarianceDecayRate = varianceDecayRate;
    agentOpts.ExplorationModel.VarianceMin = 0.005 * tauMax;
    
    % --- TD3-Specific Stability Settings ---
    agentOpts.PolicyUpdateFrequency = 2;
    agentOpts.TargetSmoothFactor = 0.005;
    
    % Narrow target policy smoothing to prevent washing out high-frequency control
    agentOpts.TargetPolicySmoothModel.Variance = 0.02 * tauMax;
    agentOpts.TargetPolicySmoothModel.LowerLimit = -0.1 * tauMax;
    agentOpts.TargetPolicySmoothModel.UpperLimit =  0.1 * tauMax;
    
    % --- Asymmetric Learning Rates ---
    agentOpts.CriticOptimizerOptions(1).LearnRate = 2e-4;      
    agentOpts.CriticOptimizerOptions(2).LearnRate = 2e-4;   
    % --- Asymmetric Learning Rates & Weight Decay Protection ---
    agentOpts.ActorOptimizerOptions.LearnRate = 5e-9;          

    % FIX: Add L2 Regularization to anchor the actor's weights 
    % This acts as a soft penalty that stops the actor from swinging too far from the base configurations
    agentOpts.ActorOptimizerOptions.L2RegularizationFactor = 1e-4; 

    agentOpts.CriticOptimizerOptions(1).LearnRate = 9e-3;      
    agentOpts.CriticOptimizerOptions(2).LearnRate = 9e-3;
    
    agentOpts.ActorOptimizerOptions.GradientThreshold = 1;
    agentOpts.CriticOptimizerOptions(1).GradientThreshold = 1;
    agentOpts.CriticOptimizerOptions(2).GradientThreshold = 1;
    
    agentOpts.MiniBatchSize = 128;
    agentOpts.ExperienceBufferLength = 1e6;
    agentOpts.SampleTime = env.dt;
    agentOpts.DiscountFactor = 0.99;
    
    % Instantiate the feedforward agent
    agent = rlTD3Agent(obsInfo, actInfo, agtInitOpts, agentOpts);
end