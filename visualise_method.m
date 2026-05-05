% VISUALISE_METHOD.M
% Standalone visualisation for a single thermal-visible image pair.
% Produces publication-quality figures showing what each method does.
%
% Outputs (saved to Results/visualisations/):
%   1. CLAHE preprocessing effect (3-panel + histograms)
%   2. Keypoint detection comparison across methods
%   3. Putative matches with connecting lines (before RANSAC)
%   4. Final matches with connecting lines (after RANSAC)
%   5. Overlay: thermal warped onto visible (checkerboard + alpha blend)
%   6. Difference heatmap: registered vs visible
%   7. Side-by-side registration summary (4-panel)

clear; close all; clc;
thisFolder = fileparts(mfilename('fullpath'));
addpath(thisFolder);
addpath(genpath(thisFolder));

outRoot = fullfile(thisFolder, 'Results', 'visualisations');
if ~isfolder(outRoot), mkdir(outRoot); end

Lc = 6;

%% Load images
fprintf('Select THERMAL image...\n');
[f1,p1] = uigetfile({'*.jpg;*.bmp;*.png;*.tif','Images'},'Select THERMAL image');
if isequal(f1,0), error('Cancelled.'); end
[f2,p2] = uigetfile({'*.jpg;*.bmp;*.png;*.tif','Images'},'Select VISIBLE image');
if isequal(f2,0), error('Cancelled.'); end

I_therm_raw = imread(fullfile(p1,f1));
I_vis_raw   = imread(fullfile(p2,f2));

if size(I_therm_raw,1) > 480
    I_therm_raw = imresize(I_therm_raw, 480/size(I_therm_raw,1));
end
if size(I_vis_raw,1) > 480
    I_vis_raw = imresize(I_vis_raw, 480/size(I_vis_raw,1));
end

pair_id = f1(1:max(1,length(f1)-4));

if size(I_therm_raw,3)==3, I_therm_g = rgb2gray(I_therm_raw);
else,                       I_therm_g = I_therm_raw; end
if size(I_vis_raw,3)==3,   I_vis_g   = rgb2gray(I_vis_raw);
else,                       I_vis_g   = I_vis_raw; end

I_therm_d = double(I_therm_g);
I_vis_d   = double(I_vis_g);

fprintf('Thermal: %dx%d  Visible: %dx%d\n', ...
    size(I_therm_d,2), size(I_therm_d,1), ...
    size(I_vis_d,2),   size(I_vis_d,1));

%% CLAHE preprocessing
I_clahe_u8 = adapthisteq(uint8(I_therm_d), 'NumTiles',[8 8], 'ClipLimit',0.02);
I_clahe    = double(I_clahe_u8);

% =========================================================================
%  FIGURE 1: CLAHE preprocessing effect
% =========================================================================
fprintf('\nFigure 1: CLAHE preprocessing...\n');
fig1 = figure('Name','CLAHE Preprocessing','Position',[50 50 1200 700]);

subplot(2,3,1); imshow(uint8(I_therm_d)); title('Thermal — original','FontSize',11);
subplot(2,3,2); imshow(I_clahe_u8);       title('Thermal — CLAHE enhanced','FontSize',11);
subplot(2,3,3); imshow(uint8(I_vis_d));   title('Visible','FontSize',11);

subplot(2,3,4);
histogram(I_therm_d(:), 64, 'FaceColor',[0.2 0.4 0.8], 'EdgeColor','none');
title('Thermal histogram — original'); xlabel('Intensity'); ylabel('Count');
xline(mean(I_therm_d(:)),'r--','Mean','LineWidth',1.5);

subplot(2,3,5);
histogram(I_clahe(:), 64, 'FaceColor',[0.9 0.5 0.1], 'EdgeColor','none');
title('Thermal histogram — CLAHE'); xlabel('Intensity');
xline(mean(I_clahe(:)),'r--','Mean','LineWidth',1.5);

subplot(2,3,6);
histogram(I_vis_d(:), 64, 'FaceColor',[0.2 0.7 0.3], 'EdgeColor','none');
title('Visible histogram'); xlabel('Intensity');
xline(mean(I_vis_d(:)),'r--','Mean','LineWidth',1.5);

sgtitle('Effect of CLAHE Preprocessing on Thermal Image','FontSize',13,'FontWeight','bold');
saveas(fig1, fullfile(outRoot, [pair_id '_fig1_clahe.png']));
fprintf('  Saved fig1_clahe.png\n');

% =========================================================================
%  RUN ALL METHODS — collect keypoints and matches
% =========================================================================
fprintf('\nRunning all methods (this may take ~30s)...\n');
maxRMSE = 4*ceil(size(I_vis_d,1)/300);

results = struct();

% Method A
fprintf('  Method A...\n');
try
    [P1a, P2a] = cp_registration(I_therm_d, I_vis_d, 20, maxRMSE, 0, 1, 0, Lc, 0, I_vis_d);
    [cor1a,~,~] = cp_cornerDetection(I_therm_d,[],[],[],[],0,1,1,Lc,0);
    [cor2a,~,~] = cp_cornerDetection(I_vis_d,[],[],[],[],0,1,1,Lc,0);
    [Ha, tfa]   = mm_computeHomographyFromPoints(P1a, P2a);
    Ia_reg      = imwarp(I_therm_d, tfa, 'OutputView', imref2d(size(I_vis_d)));
    results.A = struct('cor1',cor1a,'cor2',cor2a,'P1',P1a,'P2',P2a,...
                       'H',Ha,'I_reg',Ia_reg,'label','A: Original CAO-C2F');
    fprintf('    KP1=%d KP2=%d final=%d\n', size(cor1a,1),size(cor2a,1),size(P1a,1));
catch ME
    fprintf('    Method A failed: %s\n', ME.message);
    results.A = [];
end

% Method B
fprintf('  Method B...\n');
try
    [P1b, P2b, ~, ~, exB] = cp_registration_v2(I_clahe, I_vis_d, 20, maxRMSE, ...
        0, 1, 0, Lc, 0, I_vis_d, []);
    [Hb, tfb] = mm_computeHomographyFromPoints(P1b, P2b);
    Ib_reg    = imwarp(I_clahe, tfb, 'OutputView', imref2d(size(I_vis_d)));
    results.B = struct('cor1',exB.cor1,'cor2',exB.cor2,'P1',P1b,'P2',P2b,...
                       'put1',exB.putative_pts1,'put2',exB.putative_pts2,...
                       'H',Hb,'I_reg',Ib_reg,'label','B: CLAHE + CAO');
    fprintf('    KP1=%d KP2=%d final=%d\n', exB.n_kp1,exB.n_kp2,exB.n_final);
catch ME
    fprintf('    Method B failed: %s\n', ME.message);
    results.B = [];
end

% Method C
fprintf('  Method C...\n');
try
    [P1c, P2c, ~, ~, exC] = cp_registration_v2(I_clahe, I_vis_d, 20, maxRMSE, ...
        0, 1, 0, Lc, 0, I_vis_d, I_clahe);
    [Hc, tfc] = mm_computeHomographyFromPoints(P1c, P2c);
    Ic_reg    = imwarp(I_clahe, tfc, 'OutputView', imref2d(size(I_vis_d)));
    results.C = struct('cor1',exC.cor1,'cor2',exC.cor2,'P1',P1c,'P2',P2c,...
                       'put1',exC.putative_pts1,'put2',exC.putative_pts2,...
                       'H',Hc,'I_reg',Ic_reg,'label','C: CLAHE + Hybrid orientation');
    fprintf('    KP1=%d KP2=%d final=%d\n', exC.n_kp1,exC.n_kp2,exC.n_final);
catch ME
    fprintf('    Method C failed: %s\n', ME.message);
    results.C = [];
end

% Method D
fprintf('  Method D...\n');
try
    [P1d, P2d, ~, ~, exD] = cp_registration_v3(I_clahe, I_vis_d, 20, maxRMSE, ...
        0, 1, 0, Lc, 0, I_vis_d, I_clahe);
    [Hd, tfd] = mm_computeHomographyFromPoints(P1d, P2d);
    Id_reg    = imwarp(I_clahe, tfd, 'OutputView', imref2d(size(I_vis_d)));
    results.D = struct('cor1',exD.cor1,'cor2',exD.cor2,'P1',P1d,'P2',P2d,...
                       'put1',exD.putative_pts1,'put2',exD.putative_pts2,...
                       'H',Hd,'I_reg',Id_reg,'label','D: CLAHE + Hybrid + RIFT');
    fprintf('    KP1=%d KP2=%d final=%d\n', exD.n_kp1,exD.n_kp2,exD.n_final);
catch ME
    fprintf('    Method D failed: %s\n', ME.message);
    results.D = [];
end

% =========================================================================
%  FIGURE 2: Keypoint detection comparison
% =========================================================================
fprintf('\nFigure 2: Keypoint detection...\n');
method_keys = {'A','B','C','D'};
fig2 = figure('Name','Keypoint Detection','Position',[50 50 1400 400]);
for k = 1:4
    key = method_keys{k};
    subplot(1,4,k);
    if ~isempty(results.(key))
        imshow(uint8(I_clahe)); hold on;
        cor = results.(key).cor1;
        plot(cor(:,2), cor(:,1), 'y+', 'MarkerSize',4, 'LineWidth',0.8);
        title(sprintf('%s\n%d keypoints', results.(key).label, size(cor,1)), ...
            'FontSize',9);
    else
        imshow(uint8(I_clahe));
        title(sprintf('Method %s\nFailed',key),'FontSize',9);
    end
end
sgtitle('Keypoint detection on thermal image (CLAHE)','FontSize',12,'FontWeight','bold');
saveas(fig2, fullfile(outRoot, [pair_id '_fig2_keypoints.png']));
fprintf('  Saved fig2_keypoints.png\n');

% =========================================================================
%  FIGURE 3: Final matches with connecting lines (side by side)
% =========================================================================
fprintf('\nFigure 3: Final matches...\n');
fig3 = figure('Name','Final Matches','Position',[50 50 1400 800]);

for k = 1:4
    key = method_keys{k};
    subplot(2,2,k);
    r = results.(key);
    if isempty(r)
        axis off; title(sprintf('Method %s — failed',key)); continue;
    end

    % Build side-by-side image
    [h1,w1] = size(I_clahe);
    [h2,w2] = size(I_vis_d);
    hh = max(h1,h2);
    combo = zeros(hh, w1+w2+10);
    combo(1:h1,1:w1)          = mat2gray(I_clahe);
    combo(1:h2,w1+11:w1+10+w2) = mat2gray(I_vis_d);
    imshow(combo); hold on;

    % Draw match lines
    P1 = r.P1;  P2 = r.P2;
    colors = lines(size(P1,1));
    for m = 1:size(P1,1)
        x1 = P1(m,1);  y1 = P1(m,2);
        x2 = P2(m,1) + w1 + 10;  y2 = P2(m,2);
        line([x1 x2],[y1 y2],'Color',colors(m,:),'LineWidth',1.2);
        plot(x1,y1,'o','Color',colors(m,:),'MarkerSize',4,'LineWidth',1);
        plot(x2,y2,'o','Color',colors(m,:),'MarkerSize',4,'LineWidth',1);
    end
    title(sprintf('%s — %d final matches', r.label, size(P1,1)),'FontSize',9);
end
sgtitle('Final matches after RANSAC (thermal | visible)','FontSize',12,'FontWeight','bold');
saveas(fig3, fullfile(outRoot, [pair_id '_fig3_final_matches.png']));
fprintf('  Saved fig3_final_matches.png\n');

% =========================================================================
%  FIGURE 4: Overlay comparison — checkerboard
% =========================================================================
fprintf('\nFigure 4: Checkerboard overlays...\n');
fig4 = figure('Name','Checkerboard Overlay','Position',[50 50 1400 400]);
method_structs = {results.A, results.B, results.C, results.D};

for k = 1:4
    subplot(1,4,k);
    r = method_structs{k};
    if isempty(r)
        axis off; title(sprintf('Method %s — failed', method_keys{k})); continue;
    end
    cb = local_checkerboard_overlay(r.I_reg, I_vis_d, 40);
    imshow(cb);
    [rmse_k, ncc_k, ssim_k] = mm_computeImageMetrics(r.I_reg, I_vis_d);
    title(sprintf('%s\nRMSE=%.1f NCC=%.3f', r.label, rmse_k, ncc_k),'FontSize',8);
end
sgtitle('Checkerboard overlay: registered thermal vs visible','FontSize',12,'FontWeight','bold');
saveas(fig4, fullfile(outRoot, [pair_id '_fig4_checkerboard.png']));
fprintf('  Saved fig4_checkerboard.png\n');

% =========================================================================
%  FIGURE 5: Alpha blend overlay
% =========================================================================
fprintf('\nFigure 5: Alpha blend overlays...\n');
fig5 = figure('Name','Alpha Blend Overlay','Position',[50 50 1400 400]);

for k = 1:4
    subplot(1,4,k);
    r = method_structs{k};
    if isempty(r)
        axis off; title(sprintf('Method %s — failed', method_keys{k})); continue;
    end
    blend = local_alpha_blend(r.I_reg, I_vis_d, 0.5);
    imshow(blend);
    title(r.label,'FontSize',9);
end
sgtitle('Alpha blend (50/50): registered thermal (red) + visible (green)','FontSize',12,'FontWeight','bold');
saveas(fig5, fullfile(outRoot, [pair_id '_fig5_alpha_blend.png']));
fprintf('  Saved fig5_alpha_blend.png\n');
% =========================================================================
%  FIGURE 8: Colour composite overlay — the classic registration figure
%  Thermal → Red channel, Visible → Green channel, Average → Blue channel
%  Perfect alignment: edges appear grey/white (all channels equal)
%  Misalignment: red fringing (thermal ahead) or green fringing (visible ahead)
% =========================================================================
fprintf('\nFigure 8: Colour composite overlay...\n');
fig8 = figure('Name','Colour Composite','Position',[50 50 1400 400]);

for k = 1:4
    subplot(1,4,k);
    r = method_structs{k};
    if isempty(r)
        axis off; title(sprintf('Method %s — failed', method_keys{k})); continue;
    end

    A_ = mat2gray(double(r.I_reg));
    B_ = mat2gray(double(I_vis_d));
    if ~isequal(size(A_), size(B_))
        rr = min(size(A_,1),size(B_,1));
        cc = min(size(A_,2),size(B_,2));
        A_ = A_(1:rr,1:cc);  B_ = B_(1:rr,1:cc);
    end

    % Build RGB: thermal=red, visible=green, average=blue
    composite = cat(3, A_, B_, 0.5*(A_+B_));
    imshow(composite);

    [rmse_k, ncc_k, ~] = mm_computeImageMetrics(r.I_reg, I_vis_d);
    title(sprintf('%s\nRMSE=%.1f NCC=%.3f', r.label, rmse_k, ncc_k), 'FontSize', 8);
end
sgtitle('Colour composite: thermal (red) vs visible (green) — grey = aligned', ...
    'FontSize', 12, 'FontWeight', 'bold');
saveas(fig8, fullfile(outRoot, [pair_id '_fig8_composite.png']));
fprintf('  Saved fig8_composite.png\n');
% =========================================================================
%  FIGURE 6: Difference heatmaps
% =========================================================================
fprintf('\nFigure 6: Error heatmaps...\n');
fig6 = figure('Name','Error Heatmaps','Position',[50 50 1400 400]);
all_err_maps = cell(1,4);
max_err = 0;

for k = 1:4
    r = method_structs{k};
    if ~isempty(r)
        A_ = double(r.I_reg);
        B_ = double(I_vis_d);
        if ~isequal(size(A_),size(B_))
            rr = min(size(A_,1),size(B_,1));
            cc = min(size(A_,2),size(B_,2));
            A_ = A_(1:rr,1:cc);  B_ = B_(1:rr,1:cc);
        end
        h_g = fspecial('gaussian',15,5);
        em  = imfilter(abs(A_-B_), h_g, 'replicate');
        all_err_maps{k} = em;
        max_err = max(max_err, max(em(:)));
    end
end

for k = 1:4
    subplot(1,4,k);
    r = method_structs{k};
    if isempty(r) || isempty(all_err_maps{k})
        axis off; title(sprintf('Method %s — failed',method_keys{k})); continue;
    end
    imagesc(all_err_maps{k}, [0, max_err]);
    colormap(gca, jet);  axis image off;
    rmse_k = sqrt(mean(all_err_maps{k}(:).^2));
    title(sprintf('%s\nRMSE=%.1f', r.label, rmse_k),'FontSize',8);
end
colorbar;
sgtitle('Registration error heatmap (red = high error)','FontSize',12,'FontWeight','bold');
saveas(fig6, fullfile(outRoot, [pair_id '_fig6_heatmaps.png']));
fprintf('  Saved fig6_heatmaps.png\n');

% =========================================================================
%  FIGURE 7: Full summary 4-panel per method
% =========================================================================
fprintf('\nFigure 7: Full registration summary...\n');
fig7 = figure('Name','Registration Summary','Position',[50 50 1200 900]);

titles_rows = {'Original thermal','CLAHE enhanced','Registered','Visible (reference)'};
for k = 1:4
    r = method_structs{k};
    base = (k-1)*4;

    subplot(4,4,base+1);
    imshow(uint8(I_therm_d));
    if k==1, ylabel(sprintf('Method %s',method_keys{k}),'FontSize',10,'FontWeight','bold'); end
    if k==1, title(titles_rows{1},'FontSize',9); end

    subplot(4,4,base+2);
    imshow(uint8(I_clahe));
    if k==1, title(titles_rows{2},'FontSize',9); end

    subplot(4,4,base+3);
    if ~isempty(r)
        imshow(mat2gray(r.I_reg));
        [rmse_k,ncc_k,~] = mm_computeImageMetrics(r.I_reg, I_vis_d);
        xlabel(sprintf('RMSE=%.1f NCC=%.3f',rmse_k,ncc_k),'FontSize',8);
    else
        axis off; text(0.5,0.5,'Failed','Units','normalized','HorizontalAlignment','center');
    end
    if k==1, title(titles_rows{3},'FontSize',9); end

    subplot(4,4,base+4);
    imshow(uint8(I_vis_d));
    if k==1, title(titles_rows{4},'FontSize',9); end
end
sgtitle(sprintf('Registration summary — %s', strrep(pair_id,'_',' ')), ...
    'FontSize',12,'FontWeight','bold');
saveas(fig7, fullfile(outRoot, [pair_id '_fig7_summary.png']));
fprintf('  Saved fig7_summary.png\n');

fprintf('\n=== All figures saved to: %s ===\n', outRoot);
fprintf('Files produced:\n');
fprintf('  fig1_clahe.png         — CLAHE preprocessing effect + histograms\n');
fprintf('  fig2_keypoints.png     — keypoint detection across methods\n');
fprintf('  fig3_final_matches.png — final matches with connecting lines\n');
fprintf('  fig4_checkerboard.png  — checkerboard overlay (best for misalignment)\n');
fprintf('  fig5_alpha_blend.png   — 50/50 alpha blend (thermal red, visible green)\n');
fprintf('  fig6_heatmaps.png      — per-pixel error heatmaps\n');
fprintf('  fig7_summary.png       — full 4-row summary grid\n');

% =========================================================================
%  LOCAL HELPER FUNCTIONS
% =========================================================================
function out = local_checkerboard_overlay(I_reg, I_ref, tile_size)
% Checkerboard blend — alternating tiles from each image.
% Best for visually judging alignment: edges should be continuous at tile borders.
[h, w] = size(I_ref);
A = mat2gray(double(I_reg));
B = mat2gray(double(I_ref));
if ~isequal(size(A),[h w])
    A = imresize(A,[h w]);
end
mask = false(h,w);
for r = 1:tile_size:h
    for c = 1:tile_size:w
        rb = min(r+tile_size-1,h);  cb = min(c+tile_size-1,w);
        tile_r = ceil(r/tile_size);  tile_c = ceil(c/tile_size);
        if mod(tile_r+tile_c,2)==0
            mask(r:rb,c:cb) = true;
        end
    end
end
out = zeros(h,w);
out(mask)  = A(mask);
out(~mask) = B(~mask);
end

function out = local_alpha_blend(I_reg, I_ref, alpha)
% Alpha blend — thermal in red channel, visible in green channel.
% Misaligned edges show as colour fringing; perfect alignment = grey.
[h, w] = size(I_ref);
A = mat2gray(double(I_reg));
B = mat2gray(double(I_ref));
if ~isequal(size(A),[h w])
    A = imresize(A,[h w]);
end
out = zeros(h,w,3);
out(:,:,1) = alpha*A + (1-alpha)*B;   % red   = thermal
out(:,:,2) = (1-alpha)*A + alpha*B;   % green = visible
out(:,:,3) = 0.5*(A+B);               % blue  = average
end
