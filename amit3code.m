% Image Fusion using SWT and Plug-and-Play (PnP) Optimization with DnCNN

% Read and preprocess the images
[file, pathname] = uigetfile('*','Load Image 1'); cd(pathname);
y = imread(file);
[file, pathname] = uigetfile('*','Load Image 2'); cd(pathname);
z = imread(file);

image1 = double(y);
image2 = double(z);

% Convert to grayscale if RGB
if size(image1, 3) == 3, image1 = rgb2gray(image1); end
if size(image2, 3) == 3, image2 = rgb2gray(image2); end

% Check size
if ~isequal(size(image1), size(image2)), error('Images must be same size'); end

% SWT decomposition (level 1)
level = 1;
[cA1, cH1, cV1, cD1] = swt2(image1, level, 'db1');
[cA2, cH2, cV2, cD2] = swt2(image2, level, 'db1');

% === LOW-FREQ FUSION: SPATIAL FREQUENCY BASED ===
SF1 = sqrt(mean2(diff(cA1,1,1).^2) + mean2(diff(cA1,1,2).^2));
SF2 = sqrt(mean2(diff(cA2,1,1).^2) + mean2(diff(cA2,1,2).^2));
total_SF = SF1 + SF2;
if total_SF > 0
    w1 = SF1 / total_SF; w2 = SF2 / total_SF;
else
    w1 = 0.5; w2 = 0.5;
end
fused_cA = w1 * cA1 + w2 * cA2;

% === HIGH-FREQ FUSION: LOCAL ENERGY + MAX SELECTION ===
window_size = 5; kernel = ones(window_size);

energyH1 = sqrt(imfilter(cH1.^2, kernel, 'symmetric'));
energyH2 = sqrt(imfilter(cH2.^2, kernel, 'symmetric'));
maskH = energyH1 >= energyH2;
fused_cH = maskH .* cH1 + (~maskH) .* cH2;

energyV1 = sqrt(imfilter(cV1.^2, kernel, 'symmetric'));
energyV2 = sqrt(imfilter(cV2.^2, kernel, 'symmetric'));
maskV = energyV1 >= energyV2;
fused_cV = maskV .* cV1 + (~maskV) .* cV2;

energyD1 = sqrt(imfilter(cD1.^2, kernel, 'symmetric'));
energyD2 = sqrt(imfilter(cD2.^2, kernel, 'symmetric'));
maskD = energyD1 >= energyD2;
fused_cD = maskD .* cD1 + (~maskD) .* cD2;

% Inverse SWT to get initial fused image
fused_image_swt = iswt2(fused_cA, fused_cH, fused_cV, fused_cD, 'db1');

% === PLUG-AND-PLAY OPTIMIZATION USING DnCNN ===
net = denoisingNetwork('dncnn');  % Pretrained network
u = fused_image_swt;              % Initial estimate
f = fused_image_swt;              % Observation
lambda = 0.1;                     % Regularization strength
numIter = 10;                     % Number of PnP iterations

for k = 1:numIter
    % Step 1: Data consistency
    u = (u + lambda * f) / (1 + lambda);
    % Step 2: Denoising (proximal step)
    u = denoiseImage(u, net);
    fprintf('PnP Iteration %d completed\n', k);
end

fused_image_pnp = u;

% Display results
figure;
subplot(1,3,1); imshow(image1, []); title('Image 1');
subplot(1,3,2); imshow(image2, []); title('Image 2');
subplot(1,3,3); imshow(fused_image_pnp, []); title('Fused Image (PnP-DnCNN)');

% Save result
fused_image_scaled = uint8(255 * mat2gray(fused_image_pnp));
% imwrite(fused_image_scaled, 'fused_image_pnp.jpg');

