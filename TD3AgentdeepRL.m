%% TD3 AGENT

function agent = TD3AgentdeepRL(env)
    obsInfo = getObservationInfo(env);
    actInfo = getActionInfo(env);

    agtInitOpts = rlAgentInitializationOptions(NumHiddenUnit=64, UseRNN=false); %see if need to change UseRNN to true
    agtInitOpts.Normalization = 'rescale-zero-one'; %rescales observation inputs to be between 0 and 1 - training is more stable

    %agentOpts = rlTD3AgentOptions(); - use this later to tune actual TD3 hyperparameters
    % when using line above, add 'agentOpts' after agtInitOpts in line below 
    agent = rlTD3Agent(obsInfo, actInfo, agtInitOpts); %MATLAB constructs the TD3 agent
end
