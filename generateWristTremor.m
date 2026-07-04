function torque_seq = generateWristTremor(t_vector, tremor_magnitude)
    % Inputs:
    % t_vector         - The time array from your main script (e.g., 0:0.01:15)
    % tremor_magnitude - Multiplier for tremor intensity (e.g., 1.0)

    
    % Fixed configuration boundaries for Parkinsonian tremor
    first_harmonics_interval = [4, 6];   % 4-6 Hz band
    second_harmonics_interval = [8, 10]; % 8-10 Hz band
    
    % Peak voluntary torque limit for the wrist flex/extension joint (0.5 Nm)
    wrist_max_torque = 0.5 * tremor_magnitude;

    %% 1. Generate Tremor Frequencies and Base Waves
    first_frequency = unifrnd(first_harmonics_interval(1), first_harmonics_interval(2));
    second_frequency = unifrnd(second_harmonics_interval(1), second_harmonics_interval(2));
    
    % Low-amplitude physiological background white noise
    white_noise = rand(size(t_vector)) * 0.001;
    
    % Core sinusoidal oscillations using your exact simulation timeline
    first_wave = sin(2 * pi * first_frequency * t_vector);
    second_wave = sin(2 * pi * second_frequency * t_vector);

    %% 2. Generate Tremor Amplitudes (dB translation)
    ampl_1 = 10 ^ (unifrnd(-5, 0) / 20);
    ampl_2 = 10 ^ (unifrnd(-20, -10) / 20);

    %% 3. Combine Components & Scale to Physical Limits
    generated_signal = ampl_1 * first_wave + ampl_2 * second_wave + white_noise;
    
    % Dynamic range normalization between -1 and 1
    min_sig = min(generated_signal);
    max_sig = max(generated_signal);
    
    if max_sig ~= min_sig
        normalized_signal = -1 + 2 * (generated_signal - min_sig) / (max_sig - min_sig);
    else
        normalized_signal = zeros(size(generated_signal));
    end
    
    % Clean up potential numerical anomalies
    normalized_signal(isnan(normalized_signal) | isinf(normalized_signal)) = 0;
    
    % Scale to actual wrist joint torque envelope
    torque_seq = normalized_signal * wrist_max_torque;
    
    % Structural initialization sign shift (+1 or -1) 
    % Note: Removed the per-timestep element-by-element random flipping to 
    % prevent numerical integration drift.
    direction_shift = randi([0, 1]) * 2 - 1; 
    torque_seq = torque_seq * direction_shift;
    figure(6); clf;
    plot(torque_seq);
end

function val = unifrnd(low, high)
    val = low + (high - low) * rand();
end

