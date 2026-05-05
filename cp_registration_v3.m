function [regis_points1, regis_points2, Runtime, cor12, extra] = ...
        cp_registration_v3(I1, I2, maxtheta, maxErr, iteration, ...
                           zoomascend, zoomdescend, Lc, showflag, I2ori, I_clahe)
%CP_REGISTRATION_V3  CAO-C2F pipeline with RIFT descriptor.
%
%   Identical to cp_registration_v2 EXCEPT:
%     - Descriptor: cp_descriptor_RIFT (192-D phase-congruency MIM)
%     - BBF ratio threshold: 0.85 (v2 uses 0.97)
%       RIFT descriptors are more distinct than SIFT-style gradient
%       descriptors, so Lowe's ratio test must be loosened accordingly.
%       0.85 is consistent with values reported in Li et al. (2020).

if nargin < 11, I_clahe = []; end

fprintf('\n[cp_registration_v3-RIFT] Registrating (CLAHE=%s, hybrid=%s)...\n', ...
    mat2str(~isempty(I_clahe)), mat2str(~isempty(I_clahe)));

%% 1. Corner detection
tic;
use_hybrid = ~isempty(I_clahe);
if use_hybrid
    [cor1, orientation1, ~, orient_method1] = cp_cornerDetection_hybrid(...
        I1, I_clahe, [], [], [], [], 0, 1, 1, Lc, iteration==0);
else
    [cor1, orientation1, ~] = cp_cornerDetection(...
        I1, [], [], [], [], 0, 1, 1, Lc, iteration==0);
    orient_method1 = ones(size(cor1,1),1);
end
[cor2, orientation2, ~] = cp_cornerDetection(...
    I2, [], [], [], [], [], 1, 1, Lc, iteration==0);
CFO_time = toc;
cor12 = [cor1(:,2) cor1(:,1); 0 0; cor2(:,2) cor2(:,1)];

I1    = double(I1);
I2    = double(I2);
I2ori = double(I2ori);

%% 2. RIFT Descriptors
tic;
scale12 = 36;
cols1 = cor1(:,1);  rows1 = cor1(:,2);
s1    = scale12 * ones(size(cols1));
o1    = (iteration>0)*zeros(size(cols1)) + (iteration==0)*orientation1;
key1  = [rows1'; cols1'; s1'; o1'];
des1  = cp_descriptor_RIFT(I1, key1);

cols2 = cor2(:,1);  rows2 = cor2(:,2);
o2    = (iteration>0)*zeros(size(cols2)) + (iteration==0)*orientation2;
s2    = scale12 * ones(size(cols2));
key2  = [rows2'; cols2'; s2'; o2'];

zoomstepup   = 1;
zoomstepdown = 0.5;
des2  = zeros([192, size(cor2,1), zoomascend+zoomdescend+1]);
des2(:,:,1) = cp_descriptor_RIFT(I2, key2);

level = 1;
scale = size(I2ori,1) / size(I2,1);
if iteration == 0
    for zi = 1:zoomascend
        level = level+1;  key2z = key2;
        I2zoom = imresize(I2ori, (1+zoomstepup*zi)/scale);
        key2z(1:2,:) = floor((1+zoomstepup*zi)*key2z(1:2,:));
        des2(:,:,level) = cp_descriptor_RIFT(I2zoom, key2z);
    end
    for zi = 1:zoomdescend
        level = level+1;  key2z = key2;
        I2zoom = imresize(I2ori, (1-zoomstepdown*zi)/scale);
        key2z(1:2,:) = floor((1-zoomstepdown*zi)*key2z(1:2,:));
        des2(:,:,level) = cp_descriptor_RIFT(I2zoom, key2z);
    end
end
descriptortoc = toc;

%% 3. BBF matching — threshold 0.85 (loosened for RIFT)
des1 = single(des1);
des2 = single(des2);
[matchIndex1, matchIndex2, zoom] = cp_match(des1', des2, 0.85);
zoomscale = (zoom==1)*1 + ...
    (zoom>1 & zoom<=(1+zoomascend))*(1+(zoom-1)*zoomstepup) + ...
    (zoom>(1+zoomascend))*(1-(zoom-1-zoomascend)*zoomstepdown);

regis_points111 = [cor1(matchIndex1,2) cor1(matchIndex1,1) o1(matchIndex1)];
regis_points222 = [cor2(matchIndex2,2) cor2(matchIndex2,1) o2(matchIndex2)];

fprintf('  KP-thermal=%d  KP-visible=%d  putative=%d\n', ...
    size(cor1,1), size(cor2,1), size(regis_points111,1));

if size(regis_points111,1) < 2
    error('cp_registration_v3: insufficient putative matches (%d).', ...
        size(regis_points111,1));
end

%% 4. SITAC
tic;
if iteration == 0
    delta0  = mod(round(180/pi*(regis_points222(:,3)-regis_points111(:,3))),360);
    dd = 5;  d_delta = 0:dd:360;
    n_delta = histc(delta0, d_delta);
    [~,nidx] = sort(n_delta,'descend');  n0 = nidx(1);
    nmat = [n0^2,n0,1; (n0-1)^2,n0-1,1; (n0+1)^2,n0+1,1] \ ...
           [n_delta(n0); n_delta(n0-1+360/dd*(n0==1)); n_delta(n0+1-(n0==360/dd))];
    Modetheta = -nmat(2)/(2*nmat(1)) * dd;
else
    Modetheta = 0;
end

trans222 = [regis_points222(:,1)-size(I2,2)/2, regis_points222(:,2)-size(I2,1)/2] * ...
           [cos(Modetheta*pi/180) -sin(Modetheta*pi/180); ...
            sin(Modetheta*pi/180)  cos(Modetheta*pi/180)];
trans222 = [trans222(:,1)+size(I2,2)/2, trans222(:,2)+size(I2,1)/2];

phi_uv = cp_atan(zoomscale*trans222(:,2)-regis_points111(:,2), ...
                 zoomscale*trans222(:,1)+size(I1,2)-regis_points111(:,1));

dd = 5;  d_phi = -90:dd:90;
n_phi = histc(phi_uv, d_phi);
[~,nidx] = sort(n_phi,'descend');  n0 = nidx(1);
interval_index = find(n_phi < n_phi(n0)*0.2) - n0;
left_phi  = interval_index(interval_index<0);
right_phi = interval_index(interval_index>0);
if isempty(left_phi),  left_phi  = -(n0-1);          end
if isempty(right_phi), right_phi = length(n_phi)-n0;  end
maxtheta1 = -dd*left_phi(end);
maxtheta2 =  dd*right_phi(1);
nmat = [n0^2,n0,1; (n0-1+180/dd*(n0==1))^2,n0-1+180/dd*(n0==1),1; ...
        (n0+1-(n0==180/dd))^2,n0+1-(n0==180/dd),1] \ ...
       [n_phi(n0); n_phi(n0-1+180/dd*(n0==1)); n_phi(n0+1-(n0==180/dd))];
ModePhi = (-nmat(2)/(2*nmat(1)) - 90/dd) * dd;
delta1  = ModePhi - maxtheta1;
delta2  = ModePhi + maxtheta2;
valid0  = find(phi_uv >= delta1 & phi_uv <= delta2);

Dist     = sqrt((zoomscale*trans222(valid0,2)-regis_points111(valid0,2)).^2 + ...
               (zoomscale*trans222(valid0,1)+size(I1,2)-regis_points111(valid0,1)).^2);
meandist = mean(Dist);
valid1   = find(Dist >= 0.5*meandist & Dist <= 1.5*meandist);

regis_points11 = regis_points111(valid0(valid1),:);
regis_points22 = regis_points222(valid0(valid1),:);
SITAC_TIME = toc;

%% 5. RANSAC
correctindex = cp_mismatchRemoval(regis_points11, regis_points22, I1, I2, maxErr);
RANSAC_TIME  = toc;

regis_points1 = regis_points11(correctindex, 1:2);
regis_points2 = regis_points22(correctindex, 1:2);
Runtime = CFO_time + descriptortoc + RANSAC_TIME;

fprintf('[cp_registration_v3-RIFT] Done. KP1=%d KP2=%d putative=%d final=%d\n', ...
    size(cor1,1), size(cor2,1), size(regis_points11,1), size(regis_points1,1));

%% 6. Extra outputs
if nargout >= 5
    extra.n_kp1          = size(cor1,1);
    extra.n_kp2          = size(cor2,1);
    extra.n_putative     = size(regis_points11,1);
    extra.n_final        = size(regis_points1,1);
    extra.cor1           = cor1;
    extra.cor2           = cor2;
    extra.orientation1   = orientation1;
    extra.orientation2   = orientation2;
    extra.orient_method1 = orient_method1;
    extra.putative_pts1  = regis_points11(:,1:2);
    extra.putative_pts2  = regis_points22(:,1:2);
    extra.use_hybrid     = use_hybrid;
end
end
