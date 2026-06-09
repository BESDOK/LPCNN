
%   PS = LPCNN(MSI, PAN)
%   PS = LPCNN(MSI, PAN, w_global, EdgeGain, nEpochs, lr)

function [PS, history] = LPCNN(MSI, PAN, w_global, EdgeGain, nEpochs, lr)

    if nargin < 3 || isempty(w_global),  w_global = 1.0;  end
    if nargin < 4 || isempty(EdgeGain),  EdgeGain = 0.5;  end
    if nargin < 5 || isempty(nEpochs),   nEpochs  = 50;   end
    if nargin < 6 || isempty(lr),        lr       = 1e-3; end

    PAN = double(PAN);
    MSI = double(MSI);
    [M, N, D] = size(MSI);

    %% --- Normalize [0,1] ------------------------------------------------
    pan_min = min(PAN(:));  pan_max = max(PAN(:));
    PAN_n   = (PAN - pan_min) / (pan_max - pan_min + eps);

    msi_min = zeros(1,D);  msi_max = zeros(1,D);
    MSI_n   = zeros(M, N, D);
    for d = 1:D
        msi_min(d)   = min(MSI(:,:,d), [], 'all');
        msi_max(d)   = max(MSI(:,:,d), [], 'all');
        MSI_n(:,:,d) = (MSI(:,:,d) - msi_min(d)) / (msi_max(d) - msi_min(d) + eps);
    end

    %% --- LSR: PAN -> MSI ------------------------------------
    PAN_Match_n = zeros(M, N, D);
    pan_vec = PAN_n(:);
    for d = 1:D
        c = polyfit(pan_vec, reshape(MSI_n(:,:,d), [], 1), 1);
        PAN_Match_n(:,:,d) = PAN_n * c(1) + c(2);
    end

    %% --- G(x) = x - AvgFilter(x) ------------------
    avg_k = ones(11, 11) / 121;
    G = @(img) img - imfilter(img, avg_k, 'replicate', 'same');
    GP  = G(PAN_n);                  % [M x N]       G(PAN)
    GP_match = zeros(M, N, D);      % G(PAN_Match_d)
    GM       = zeros(M, N, D);      % G(MSI_d)
    for d = 1:D
        GP_match(:,:,d) = G(PAN_Match_n(:,:,d));
        GM(:,:,d)       = G(MSI_n(:,:,d));
    end
    Y_target = GM;   % [M x N x D]: hedef = G(MSI_d), birim [−1, 1]

    %% --- Patch Sampling ----------------------------------------------
    pSz  = 32;  half = pSz / 2;
    nPts = 20000;
    rMin = half + 1;  rMax = M - half;
    cMin = half + 1;  cMax = N - half;
    assert(rMax >= rMin && cMax >= cMin, ...
        'Image is too small (min %dx%d pixels are required).', pSz*2, pSz*2);

    rng(42);   % tekrarlanabilirlik
    rows = randi([rMin, rMax], nPts, 1);
    cols = randi([cMin, cMax], nPts, 1);

    % X: [pSz x pSz x (1+D) x nPts]
    %    kanal 1   : G(PAN)        — uzamsal yuksek-pass
    %    kanal 2..D+1: G(MSI_d)   — spektral yuksek-pass
    % Y: [pSz x pSz x D x nPts]
    %    hedef: G(MSI_d) — CNN G(MSI)'yi yeniden uretmeyi ogrenir
    nCh_in = 1 + D;
    X = zeros(pSz, pSz, nCh_in, nPts, 'single');
    Y = zeros(pSz, pSz, D,      nPts, 'single');

    fprintf('Setting training dataset (%d ornek)...\n', nPts);
    for k = 1:nPts
        r = rows(k);  c = cols(k);
        rs = r - half : r + half - 1;
        cs = c - half : c + half - 1;
        X(:,:,1,k)   = single(GP(rs, cs));
        for d = 1:D
            X(:,:,1+d,k) = single(GM(rs, cs, d));
            Y(:,:,d,  k) = single(Y_target(rs, cs, d));
        end
    end

    %% --- ResNet ------------------------------------------------
    lg   = layerGraph();
    lg   = addLayers(lg, imageInputLayer([pSz pSz nCh_in], ...
                         'Name','inp', 'Normalization','none'));
    lg   = addLayers(lg, [
        convolution2dLayer(3, 32, 'Padding','same', 'Name','c1')
        batchNormalizationLayer('Name','bn1')
        reluLayer('Name','r1')
    ]);
    lg = connectLayers(lg, 'inp', 'c1');

    prev = 'r1';
    for b = 1:4
        nm = sprintf('blk%d', b);
        lg = addLayers(lg, [
            convolution2dLayer(3, 32, 'Padding','same', 'Name', [nm '_c1'])
            batchNormalizationLayer('Name', [nm '_bn1'])
            reluLayer('Name',              [nm '_r1'])
            convolution2dLayer(3, 32, 'Padding','same', 'Name', [nm '_c2'])
            batchNormalizationLayer('Name', [nm '_bn2'])
        ]);
        lg = addLayers(lg, additionLayer(2, 'Name', [nm '_add']));
        lg = addLayers(lg, reluLayer('Name', [nm '_relu']));
        lg = connectLayers(lg, prev,           [nm '_c1']);
        lg = connectLayers(lg, [nm '_bn2'],    [nm '_add/in1']);
        lg = connectLayers(lg, prev,           [nm '_add/in2']);
        lg = connectLayers(lg, [nm '_add'],    [nm '_relu']);
        prev = [nm '_relu'];
    end
    lg = addLayers(lg, convolution2dLayer(3, D, 'Padding','same', 'Name','c_out'));
    lg = connectLayers(lg, prev, 'c_out');

    opts = trainingOptions('adam', ...
        'MaxEpochs',           nEpochs, ...
        'InitialLearnRate',    lr, ...
        'LearnRateSchedule',   'piecewise', ...
        'LearnRateDropFactor', 0.5, ...
        'LearnRateDropPeriod', 15, ...
        'MiniBatchSize',       64, ...
        'Shuffle',             'every-epoch', ...
        'Verbose',             true, ...
        'VerboseFrequency',    10, ...
        'Plots',               'training-progress');

    fprintf('CNN egitimi: %d epoch, girdi=%d kanal, cikis=%d kanal\n', nEpochs, nCh_in, D);
    pannet_loss([], [], true);   % persistent sayaci sifirla
    net = trainnet(X, Y, dlnetwork(lg), @pannet_loss, opts);

    fprintf('  Inference: fully-conv tek gecis...\n');
    history = pannet_loss([], [], false);   % [iter x 2]: [iterasyon, egitim_loss]
    inp_pad = zeros(M + pSz, N + pSz, nCh_in, 1, 'single');
    inp_pad(:,:,1,:) = padarray(single(GP), [half half], 'replicate', 'both');
    for d = 1:D
        inp_pad(:,:,1+d,:) = padarray(single(GM(:,:,d)), [half half], 'replicate', 'both');
    end

    out_raw = forward(net, dlarray(inp_pad, 'SSCB'), 'Outputs', 'c_out');
    out_raw = double(extractdata(out_raw));   % [M+pSz x N+pSz x D x 1]

    % Padding 
    CNN_out = out_raw(half+1:half+M, half+1:half+N, :, 1);   % [M x N x D]
    % Injection: MSI + Detay 
    PS    = zeros(M, N, D);
    for d = 1:D
        detail = GP_match(:,:,d) - CNN_out(:,:,d);

        [Gx, Gy] = gradient(PAN_Match_n(:,:,d));
        G_Mag    = sqrt(Gx.^2 + Gy.^2);
        W_Map    = (G_Mag - min(G_Mag(:))) / (max(G_Mag(:)) - min(G_Mag(:)) + eps);

        % Adaptif injection
        PS_band_n    = MSI_n(:,:,d) + (detail * w_global) .* (1 + EdgeGain * W_Map);
        PS(:,:,d)    = PS_band_n * (msi_max(d) - msi_min(d)) + msi_min(d);
    end

    sam_m=0; uiqi_m=0; ssim_m=0;
    sam_p=0; uiqi_p=0; ssim_p=0;
    for d = 1:D
        ps_n     = (PS(:,:,d) - msi_min(d)) / (msi_max(d) - msi_min(d) + eps);
        sam_m    = sam_m  + calc_SAM( ps_n, MSI_n(:,:,d));
        uiqi_m   = uiqi_m + calc_UIQI(ps_n, MSI_n(:,:,d));
        ssim_m   = ssim_m + calc_SSIM(ps_n, MSI_n(:,:,d));
        sam_p    = sam_p  + calc_SAM( ps_n, PAN_n);
        uiqi_p   = uiqi_p + calc_UIQI(ps_n, PAN_n);
        ssim_p   = ssim_p + calc_SSIM(ps_n, PAN_n);
    end
    fprintf('  [MSI ref] SAM=%.4f  UIQI=%.4f  SSIM=%.4f\n', sam_m/D, uiqi_m/D, ssim_m/D);
    fprintf('  [PAN ref] SAM=%.4f  UIQI=%.4f  SSIM=%.4f\n', sam_p/D, uiqi_p/D, ssim_p/D);
    

    history(:, 3:8)     = NaN;
    verif_row           = [NaN, NaN, sam_m/D, uiqi_m/D, ssim_m/D, sam_p/D, uiqi_p/D, ssim_p/D];
    history(end+1, :)   = verif_row;
end



function loss = pannet_loss(Ypred, Ytrue, ctrl)

    persistent loss_history iter_count
    if nargin == 3
        if ctrl   % sifirla
            loss_history = zeros(0, 8);
            iter_count   = 0;
        else      % history dondur
            loss = loss_history;
        end
        return
    end
    eps_v = single(1e-6);

    %% Boyutlar: H x W x D x B  (SSCB)
    H = size(Ypred, 1);
    W = size(Ypred, 2);
    D = size(Ypred, 3);
    B = size(Ypred, 4);

    diff = Ypred - Ytrue;   % [H x W x D x B]

    %% 1. MSE  
    L_mse = mean(diff(:).^2);

    %% 2. Charbonnier 
    L_char = mean(sqrt(diff(:).^2 + eps_v));

    %% 3. SAM
    HWB    = H * W * B;
    yp_mat = reshape(Ypred, HWB, D);   % [HWB x D]
    yt_mat = reshape(Ytrue, HWB, D);
    dot_v  = sum(yp_mat .* yt_mat, 2);                       % [HWB x 1]
    np     = sqrt(sum(yp_mat.^2, 2) + eps_v);                % [HWB x 1]
    nt     = sqrt(sum(yt_mat.^2, 2) + eps_v);
    cos_v  = dot_v ./ (np .* nt);
    cos_v  = min(max(cos_v, -1 + eps_v), 1 - eps_v);
    L_sam  = mean(1 - cos_v);

    %% 4. SSIM 
    c1 = single((0.01)^2);
    c2 = single((0.03)^2);
    yp_db = reshape(Ypred, H*W, D*B);   % [H*W x D*B]
    yt_db = reshape(Ytrue, H*W, D*B);
    mu_p  = mean(yp_db, 1);             % [1 x D*B]
    mu_t  = mean(yt_db, 1);
    ypc   = yp_db - mu_p;
    ytc   = yt_db - mu_t;
    sig_p = sqrt(mean(ypc.^2, 1) + eps_v);
    sig_t = sqrt(mean(ytc.^2, 1) + eps_v);
    cov_v = mean(ypc .* ytc, 1);
    ssim_db = (2.*mu_p.*mu_t + c1) .* (2.*cov_v + c2) ./ ...
              ((mu_p.^2 + mu_t.^2 + c1) .* (sig_p.^2 + sig_t.^2 + c2));
    L_ssim = 1 - mean(ssim_db);

    %% 5. Gradient (Sobel) 
    Kx = dlarray(reshape(single([-1 0 1;-2 0 2;-1 0 1]/8), 3,3,1,1), 'SSCU');
    Ky = dlarray(reshape(single([-1 -2 -1;0 0 0;1 2 1]/8), 3,3,1,1), 'SSCU');
    b0 = dlarray(zeros(1,1,'single'), 'CU');
    % D*B kanalı [H x W x 1 x D*B] SSCB formatinda isle
    yp_conv = dlarray(reshape(Ypred, H, W, 1, D*B), 'SSCB');
    yt_conv = dlarray(reshape(Ytrue, H, W, 1, D*B), 'SSCB');
    gxp = dlconv(yp_conv, Kx, b0, 'Padding','same');
    gyp = dlconv(yp_conv, Ky, b0, 'Padding','same');
    gxt = dlconv(yt_conv, Kx, b0, 'Padding','same');
    gyt = dlconv(yt_conv, Ky, b0, 'Padding','same');
    L_grad = mean(sqrt((gxp - gxt).^2 + (gyp - gyt).^2 + eps_v), 'all');

    %% Total loss
    loss = 0.40 * L_mse   + ...
           0.20 * L_char  + ...
           0.20 * L_sam   + ...
           0.10 * L_ssim  + ...
           0.10 * L_grad;

    iter_count   = iter_count + 1;
    loss_history = [loss_history; iter_count, double(extractdata(loss)), NaN(1,6)]; %#ok<AGROW>
end


%% =========================================================================
%  YARDIMCI METRIK FONKSIYONLARI
% =========================================================================
function s = calc_SAM(A, B)
    a = A(:);  b = B(:);
    s = real(acos(min(dot(a,b) / (norm(a)*norm(b) + eps), 1)));
end

function q = calc_UIQI(A, B)
    a = A(:);  b = B(:);
    mu_a = mean(a);  mu_b = mean(b);
    sa   = std(a);   sb   = std(b);
    sab  = mean((a - mu_a) .* (b - mu_b));
    q    = (4*sab*mu_a*mu_b) / ((sa^2+sb^2+eps) * (mu_a^2+mu_b^2+eps));
end

function s = calc_SSIM(A, B)
    c1 = (0.01)^2;  c2 = (0.03)^2;
    a  = A(:);  b = B(:);
    mu_a = mean(a);  mu_b = mean(b);
    sa   = std(a);   sb   = std(b);
    sab  = mean((a - mu_a) .* (b - mu_b));
    s    = (2*mu_a*mu_b+c1)*(2*sab+c2) / ((mu_a^2+mu_b^2+c1)*(sa^2+sb^2+c2));
end