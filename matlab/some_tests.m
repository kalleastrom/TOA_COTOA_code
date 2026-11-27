%% Generate synthetic data TDOA

m = 15;
n = 30;
dim = 3;
sigma = 1e-8; % Only a small gaussian noise
miss_ratio = 0.00;
out_ratio = 0.00;

[z, gt] = generate_synthetic_txoa(m, n, dim, 'tdoa', sigma, miss_ratio, out_ratio);

%% Initialize

xt = gt.r;
yt = gt.s;
ot = gt.o;
xt = gt.r + 0.1*randn(size(gt.r));
yt = gt.s + 0.1*randn(size(gt.s));
ot = gt.o + 0.1*randn(size(gt.o));
d = z;
inliers = gt.inlmatrix;

%% LM optimization
debug = 1;
tic;
[xopt,yopt,oopt,res,jac]=tdoa_3D_bundle(d,xt,yt,ot,inliers,debug);
toc

%% Evaluate

disp(['Norm of residuals: ' num2str(norm(res))]);
disp(['Norm of gradient: ' num2str(norm(res'*jac))]);
%log(svd(full(jac)))'

%% Generate synthetic data

m = 15;
n = 30;
dim = 3;
sigma = 1e-8; % Only a small gaussian noise
miss_ratio = 0.00;
out_ratio = 0.00;

[z, gt] = generate_synthetic_txoa(m, n, dim, 'cotoa', sigma, miss_ratio, out_ratio);

%% Initialize

xt = gt.r;
yt = gt.s;
ot = gt.o;
xt = gt.r + 0.1*randn(size(gt.r));
yt = gt.s + 0.1*randn(size(gt.s));
ot = gt.o(1) + 0.1*randn(1,1);
d = z;
inliers = gt.inlmatrix;

%% LM optimization
debug = 1;
tic;
[xopt,yopt,oopt,res,jac]=tdoa_3D_bundle_constant_offset(d,xt,yt,ot,inliers,debug);
toc

%% Evaluate

disp(['Norm of residuals: ' num2str(norm(res))]);
disp(['Norm of gradient: ' num2str(norm(res'*jac))]);
%log(svd(full(jac)))'


%% Generate synthetic data

m = 15;
n = 30;
dim = 3;
sigma = 1e-8; % Only a small gaussian noise
miss_ratio = 0.00;
out_ratio = 0.00;

[z, gt] = generate_synthetic_txoa(m, n, dim, 'toa', sigma, miss_ratio, out_ratio);

%% Initialize

xt = gt.r;
yt = gt.s;
xt = gt.r + 0.1*randn(size(gt.r));
yt = gt.s + 0.1*randn(size(gt.s));
d = z;
inliers = gt.inlmatrix;

%% LM optimization
debug = 1;
tic;
[xopt,yopt,res,jac]=toa_3D_bundle(d,xt,yt,inliers,debug);
toc

%% Evaluate

disp(['Norm of residuals: ' num2str(norm(res))]);
disp(['Norm of gradient: ' num2str(norm(res'*jac))]);
%log(svd(full(jac)))'

