function torque_seq = generateWristTremor(t_vector, tremor_magnitude, epSeed)
% Literal port of the Python reference implementation (shared-oscillator,
% dB-sampled harmonic amplitudes, literature-calibrated max torque).
% NOTE: this intentionally KEEPS the reference's known issues, for
% faithfulness/comparison purposes rather than "improving" on it:
%   1. Sign flip is applied PER-TIMESTEP (np.random.choice([-1,1],
%      size=shape) equivalent), same as the Python. This will make the
%      waveform look jagged/noisy rather than a clean 4-6 Hz sinusoid,
%      because polarity flips independently at every sample.
%   2. The min-max normalization is destructive: it discards the actual
%      magnitude of the ampl_1/ampl_2 dB draws, so every trial peaks at
%      exactly wrist_max_torque regardless of what was sampled. Kept
%      as-is to match the paper's method exactly.
    if nargin > 2
        rng(epSeed)
    end
    first_harmonics_interval  = [4, 6];   % Hz
    second_harmonics_interval = [8, 10];  % Hz
    wrist_max_torque = 0.5 * tremor_magnitude; % Nm, wrist flex/ext limit

    %% 1. Shared oscillator: one frequency draw reused for the whole trial
    first_frequency  = unifrnd(first_harmonics_interval(1),  first_harmonics_interval(2));
    second_frequency = unifrnd(second_harmonics_interval(1), second_harmonics_interval(2));
    white_noise = rand(size(t_vector)) * 0.001;

    first_wave  = sin(2*pi*first_frequency  * t_vector);
    second_wave = sin(2*pi*second_frequency * t_vector);

    %% 2. dB-sampled harmonic amplitudes (fundamental strong, harmonic weak)
    ampl_1 = 10 ^ (unifrnd(-5, 0)   / 20);
    ampl_2 = 10 ^ (unifrnd(-20, -10) / 20);

    generated_signal = ampl_1 * first_wave + ampl_2 * second_wave + white_noise;

    %% 3. Normalize to wrist torque envelope (destructive - see header note)
    min_sig = min(generated_signal);
    max_sig = max(generated_signal);
    if max_sig ~= min_sig
        normalized_signal = -1 + 2 * (generated_signal - min_sig) / (max_sig - min_sig);
    else
        normalized_signal = zeros(size(generated_signal));
    end
    normalized_signal(isnan(normalized_signal) | isinf(normalized_signal)) = 0;

    torque_seq = normalized_signal * wrist_max_torque;

    %% 4. Per-timestep polarity flip (matches np.random.choice([-1,1], size=shape))
    % This is the same as the Python reference: each sample independently
    % gets +1 or -1, which will make the output look noisy/jagged rather
    % than a clean oscillation. Kept intentionally to match the paper.
    % direction_shift = randi([0, 1], size(torque_seq)) * 2 - 1;
    % torque_seq = torque_seq .* direction_shift;
    % I commented this out, as for some reason this makes the tremor motion
    % settle around 1-2 Hz instead of 4-8 Hz
end

function val = unifrnd(low, high)
    val = low + (high - low) * rand();
end