%% Generate synthetic data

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
d = z;
inliers = gt.inlmatrix;

%% LM optimization
debug = 0;
tic;
[xopt,yopt,oopt,res,jac]=tdoa_3D_bundle(d,xt,yt,ot,inliers);
toc
%[xopt,yopt]=bundletdoa(D,I,J,xt,yt,ot,debug);

%% Evaluate

norm(res)
norm(res'*jac)
%log(svd(full(jac)))'
