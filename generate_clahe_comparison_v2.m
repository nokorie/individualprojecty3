% GENERATE_CLAHE_COMPARISON_V2.M
% Generates edge comparison figures including before/after CLAHE for BOTH
% the face image and the power equipment image.
%
% Outputs:
%   fig_full_comparison.png   — 2x4 grid: all before/after combinations
%   fig_contour_quality.png   — side by side showing contour quality difference

clear; close all;

outFolder = fullfile(fileparts(mfilename('fullpath')), 'Results', 'dissertation_figures');
if ~isfolder(outFolder), mkdir(outFolder); end

CANNY_THRESH = [0.05 0.15];

%% Load images
fprintf('Select THERMAL FACE image...\n');
[f1,p1] = uigetfile({'*.jpg;*.bmp;*.png;*.tif','Images'},'Select thermal FACE image');
if isequal(f1,0), error('Cancelled.'); end

fprintf('Select THERMAL EQUIPMENT image...\n');
[f2,p2] = uigetfile({'*.jpg;*.bmp;*.png;*.tif','Images'},'Select thermal EQUIPMENT image');
if isequal(f2,0), error('Cancelled.'); end

I_face  = imread(fullfile(p1,f1));
I_equip = imread(fullfile(p2,f2));

if size(I_face,3)==3,  I_face  = rgb2gray(I_face);  end
if size(I_equip,3)==3, I_equip = rgb2gray(I_equip); end

TARGET_H = 280;
I_face  = imresize(I_face,  TARGET_H/size(I_face,1));
I_equip = imresize(I_equip, TARGET_H/size(I_equip,1));

%% CLAHE both images
I_face_clahe  = adapthisteq(I_face,  'NumTiles',[8 8],'ClipLimit',0.02);
I_equip_clahe = adapthisteq(I_equip, 'NumTiles',[8 8],'ClipLimit',0.02);

%% Canny edges — all four versions
e_face_raw   = edge(I_face,        'canny', CANNY_THRESH);
e_face_clahe = edge(I_face_clahe,  'canny', CANNY_THRESH);
e_equip_raw  = edge(I_equip,       'canny', CANNY_THRESH);
e_equip_clahe= edge(I_equip_clahe, 'canny', CANNY_THRESH);

n_fr  = sum(e_face_raw(:));
n_fc  = sum(e_face_clahe(:));
n_er  = sum(e_equip_raw(:));
n_ec  = sum(e_equip_clahe(:));
pct_face  = 100*(n_fc - n_fr)/max(n_fr,1);
pct_equip = 100*(n_ec - n_er)/max(n_er,1);

fprintf('\n=== Edge pixel counts ===\n');
fprintf('Face    — before CLAHE: %5d   after CLAHE: %5d   increase: %.0f%%\n', n_fr, n_fc, pct_face);
fprintf('Equipment — before CLAHE: %5d   after CLAHE: %5d   increase: %.0f%%\n', n_er, n_ec, pct_equip);
fprintf('\nKey finding: Face starts with %.0fx fewer edges than equipment (%.0f%% less)\n', ...
    n_er/max(n_fr,1), 100*(n_er-n_fr)/max(n_er,1));
fprintf('After CLAHE: face has %s edges than equipment\n', ...
    n_fc > n_ec ? 'MORE' : 'FEWER');

%% Build overlays
ov_fr  = local_overlay(I_face,        e_face_raw);
ov_fc  = local_overlay(I_face_clahe,  e_face_clahe);
ov_er  = local_overlay(I_equip,       e_equip_raw);
ov_ec  = local_overlay(I_equip_clahe, e_equip_clahe);

%% ── FIGURE 1: Full 2x4 comparison ──────────────────────────────────────────
fig1 = figure('Name','Full Comparison','Position',[50 50 1400 700]);

subplot(2,4,1); imshow(I_face);
title('(a) Face — original','FontSize',10,'FontWeight','bold');

subplot(2,4,2); imshow(I_face_clahe);
title('(b) Face — CLAHE enhanced','FontSize',10,'FontWeight','bold');

subplot(2,4,3); imshow(ov_fr);
title(sprintf('(c) Face edges — raw\n%d pixels',n_fr),'FontSize',10,'FontWeight','bold');

subplot(2,4,4); imshow(ov_fc);
title(sprintf('(d) Face edges — CLAHE\n%d pixels (+%.0f%%)',n_fc,pct_face),...
    'FontSize',10,'FontWeight','bold');

subplot(2,4,5); imshow(I_equip);
title('(e) Equipment — original','FontSize',10,'FontWeight','bold');

subplot(2,4,6); imshow(I_equip_clahe);
title('(f) Equipment — CLAHE enhanced','FontSize',10,'FontWeight','bold');

subplot(2,4,7); imshow(ov_er);
title(sprintf('(g) Equipment edges — raw\n%d pixels',n_er),...
    'FontSize',10,'FontWeight','bold');

subplot(2,4,8); imshow(ov_ec);
title(sprintf('(h) Equipment edges — CLAHE\n%d pixels (+%.0f%%)',n_ec,pct_equip),...
    'FontSize',10,'FontWeight','bold');

sgtitle({'Canny edge detection before and after CLAHE: facial vs power equipment thermal images',...
    'Red pixels = detected edges used by CAO-C2F contour-based keypoint detector'},...
    'FontSize',11,'FontWeight','bold');

fname1 = fullfile(outFolder,'fig_full_comparison.png');
print(fig1, fname1, '-dpng', '-r180');
fprintf('\nSaved: %s\n', fname1);

%% ── FIGURE 2: The key argument — raw face vs raw equipment ─────────────────
fig2 = figure('Name','Key Argument','Position',[50 50 900 420]);

subplot(1,2,1); imshow(ov_fr);
title(sprintf('Facial thermal image\nBefore CLAHE: %d edge pixels', n_fr),...
    'FontSize',11,'FontWeight','bold');
xlabel('Sparse, diffuse contours — few valid CAO keypoints','FontSize',9,...
    'Color',[0.6 0.1 0.1]);

subplot(1,2,2); imshow(ov_er);
title(sprintf('Power equipment thermal image\nBefore CLAHE: %d edge pixels', n_er),...
    'FontSize',11,'FontWeight','bold');
xlabel('Dense, geometric contours — CAO-C2F designed for this','FontSize',9,...
    'Color',[0.1 0.4 0.1]);

annotation('textbox',[0.1 0.01 0.8 0.07],...
    'String',sprintf(['Equipment has %.0fx more edge pixels than face before CLAHE  |  '...
    'Face increases by %.0f%% after CLAHE but contours remain fragmented'],...
    n_er/max(n_fr,1), pct_face),...
    'HorizontalAlignment','center','FontSize',9,...
    'EdgeColor','none','Color',[0.2 0.2 0.5],'FontWeight','bold');

fname2 = fullfile(outFolder,'fig_key_argument.png');
print(fig2, fname2, '-dpng', '-r180');
fprintf('Saved: %s\n', fname2);

%% ── FIGURE 3: Contour quality — face CLAHE vs equipment raw ────────────────
% Shows that even after CLAHE, face contours are fragmented vs equipment
fig3 = figure('Name','Contour Quality','Position',[50 50 900 420]);

subplot(1,2,1); imshow(ov_fc);
title(sprintf('Face after CLAHE: %d edge pixels\n(fragmented, short contours)',n_fc),...
    'FontSize',11,'FontWeight','bold');
xlabel('Short contours → unreliable CAO orientation','FontSize',9,'Color',[0.6 0.3 0.1]);

subplot(1,2,2); imshow(ov_er);
title(sprintf('Equipment before CLAHE: %d edge pixels\n(long, geometric contours)',n_er),...
    'FontSize',11,'FontWeight','bold');
xlabel('Long contours → reliable CAO orientation','FontSize',9,'Color',[0.1 0.4 0.1]);

sgtitle({'Contour quality comparison: quantity alone does not determine CAO-C2F performance',...
    'Short fragmented contours (face) motivate the hybrid orientation assignment (Method C)'},...
    'FontSize',10,'FontWeight','bold');

fname3 = fullfile(outFolder,'fig_contour_quality.png');
print(fig3, fname3, '-dpng', '-r180');
fprintf('Saved: %s\n', fname3);

fprintf('\n=== Saved to: %s ===\n', outFolder);
fprintf('Dissertation usage:\n');
fprintf('  fig_key_argument.png    → Introduction: why CAO-C2F is insufficient for faces\n');
fprintf('  fig_full_comparison.png → Methodology 3.4: CLAHE effect on both image types\n');
fprintf('  fig_contour_quality.png → Methodology 3.5: justification for hybrid orientation\n');

%% ── LOCAL HELPER ────────────────────────────────────────────────────────────
function overlay = local_overlay(I_gray, edges)
I_norm = double(I_gray) / 255;
overlay = repmat(I_norm,[1 1 3]);
overlay(:,:,1) = min(I_norm + double(edges)*0.9, 1);
overlay(:,:,2) = I_norm .* double(~edges);
overlay(:,:,3) = I_norm .* double(~edges);
end
