function f_tremor = addTremor(f_base, dt, T, freq1_range, freq2_range, mag)
% addTremor wraps a base function with simulated tremor
%
% f_base: function handle @(t) -> base torque/position
% dt: timestep
% T: total time (seconds)
% freq1_range: [low high] for first harmonic (Hz)
% freq2_range: [low high] for second harmonic (Hz)
% mag: tremor magnitude scaling

t = 0:dt:T;

% sample base signal
base = f_base(t);

% random tremor frequencies
f1 = freq1_range(1) + (freq1_range(2)-freq1_range(1))*rand;
f2 = freq2_range(1) + (freq2_range(2)-freq2_range(1))*rand;

% harmonic tremor signals
wave1 = sin(2*pi*f1*t);
wave2 = sin(2*pi*f2*t);

% random amplitudes (log-scaled like Endrei et al. 2025)
a1 = 10^((rand*5 - 5)/20);   % approx [-5,0] dB
a2 = 10^((rand*10 - 20)/20); % approx [-20,-10] dB

tremor = mag * (a1*wave1 + a2*wave2);

% white noise
noise = 0.001 * rand(size(t));

tremor = tremor + noise;

% apply to base signal (wrist flex/extension)
f_tremor = base + tremor;
end