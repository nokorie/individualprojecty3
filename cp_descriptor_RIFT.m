function descriptors = cp_descriptor_RIFT(img, keypoints)
% =========================================================================
% RIFT Descriptor — Radiation-variation Insensitive Feature Transform
% =========================================================================
% Based on:
%   Li, J., Hu, Q., & Ai, M. (2020). RIFT: Multi-modal Image Matching
%   Based on Radiation-Variation Insensitive Feature Transform.
%   IEEE Transactions on Image Processing, 29, 3296-3310.
%
% Drop-in replacement for cp_descriptor.m — same interface, 192-D output.
%
% INPUTS:
%   img        — grayscale image (H x W), double or uint8
%   keypoints  — 4 x K matrix: [x; y; scale; orientation]
%
% OUTPUT:
%   descriptors — 192 x K matrix, single precision, L2-normalised
% =========================================================================

%% Parameters
NO      = 6;    % Log-Gabor orientations (0 .. pi)
NR      = 4;    % Radial rings in log-polar grid
NS      = 8;    % Angular sectors in log-polar grid
nScale  = 4;    % Log-Gabor scales
DESC_LEN = NR * NS * NO;  % 192

% Log-Gabor filter parameters (from Li et al. 2020)
MIN_WAVELENGTH = 6;
SCALE_MULT     = 1.8;
SIGMA_ONF      = 0.55;
THETA_SIGMA    = pi / NO / 1.2;

%% Initialise
img = double(img);
[rows, cols] = size(img);
key_num = size(keypoints, 2);
descriptors = zeros(DESC_LEN, key_num);

%% Step 1: Log-Gabor Phase Congruency Maps
% One PC accumulation map per orientation.
% Log-Gabor filters applied in the frequency domain.
% PC(:,:,o) is high where edges aligned with orientation o exist —
% independent of intensity polarity, so consistent across IR and visible.

IM = fft2(img);

[uf, vf] = meshgrid(0:cols-1, 0:rows-1);
uf = ifftshift(uf - floor(cols/2)) / cols;
vf = ifftshift(vf - floor(rows/2)) / rows;
freq       = sqrt(uf.^2 + vf.^2);
freq(1,1)  = eps;
angle_freq = atan2(-vf, uf);

PC = zeros(rows, cols, NO);

for o = 1:NO
    theta_o = (o - 1) * pi / NO;

    % Angular spread — sine rule handles wrapping cleanly
    ds     = sin(angle_freq)*cos(theta_o) - cos(angle_freq)*sin(theta_o);
    dc     = cos(angle_freq)*cos(theta_o) + sin(angle_freq)*sin(theta_o);
    dtheta = abs(atan2(ds, dc));
    spread = exp(-dtheta.^2 / (2 * THETA_SIGMA^2));

    for sc = 1:nScale
        wavelength = MIN_WAVELENGTH * SCALE_MULT^(sc - 1);
        fo         = 1.0 / wavelength;

        logGabor      = exp(-(log(freq / fo)).^2 / (2 * log(SIGMA_ONF)^2));
        logGabor(1,1) = 0;  % suppress DC

        filt     = logGabor .* spread;
        response = ifft2(IM .* filt);

        PC(:,:,o) = PC(:,:,o) + abs(real(response));
    end
end

%% Step 2: Maximum Index Map (MIM)
% Each pixel labelled by its dominant PC orientation (1..NO).
% This integer label encodes local edge orientation without
% reference to gradient sign or absolute intensity.
[~, MIM] = max(PC, [], 3);

%% Step 3: Keypoint Descriptors (log-polar spatial histograms of MIM)
x_kp = keypoints(1,:);
y_kp = keypoints(2,:);
s_kp = keypoints(3,:);
th_kp = keypoints(4,:);

parfor p = 1:key_num
    xp = round(x_kp(p));
    yp = round(y_kp(p));
    sp = max(s_kp(p), 2);
    th = th_kp(p);

    R = round(sp * NR * 1.5);
    R = max(R, NR + 1);

    x_min = max(1, xp - R);  x_max = min(cols, xp + R);
    y_min = max(1, yp - R);  y_max = min(rows, yp + R);

    [DX, DY] = meshgrid(x_min - xp : x_max - xp, ...
                        y_min - yp : y_max - yp);

    % Rotate offsets by keypoint orientation (rotation invariance)
    DX_r =  cos(th) * DX + sin(th) * DY;
    DY_r = -sin(th) * DX + cos(th) * DY;

    dist = sqrt(DX_r.^2 + DY_r.^2);

    % Log-polar ring index
    ring_bounds = linspace(0, log(R + 1), NR + 1);
    log_dist    = log(dist + 1);

    % Angular sector index
    ang        = mod(atan2(DY_r, DX_r), 2*pi);
    sector_idx = min(floor(ang / (2*pi) * NS) + 1, NS);

    % Gaussian spatial weighting
    gauss_w = exp(-dist.^2 / (2 * (R / 2)^2));

    mim_patch = MIM(y_min:y_max, x_min:x_max);
    valid     = (dist > 0) & (dist <= R);

    descriptor = zeros(NR, NS, NO);

    for ri = 1:NR
        ring_mask = valid & (log_dist >= ring_bounds(ri)) & ...
                            (log_dist <  ring_bounds(ri + 1));
        if ~any(ring_mask(:)), continue; end

        for si = 1:NS
            cell_mask = ring_mask & (sector_idx == si);
            if ~any(cell_mask(:)), continue; end

            mim_vals = mim_patch(cell_mask);
            wts      = gauss_w(cell_mask);

            for oi = 1:NO
                descriptor(ri, si, oi) = descriptor(ri, si, oi) + ...
                    sum(wts(mim_vals == oi));
            end
        end
    end

    % SIFT-style normalisation: L2, clamp at 0.2, re-normalise
    descriptor = reshape(descriptor, 1, DESC_LEN);
    n = norm(descriptor);
    if n > eps, descriptor = descriptor / n; end
    descriptor = min(descriptor, 0.2);
    n = norm(descriptor);
    if n > eps, descriptor = descriptor / n; end

    descriptors(:, p) = single(descriptor');
end

descriptors = single(descriptors);
end
