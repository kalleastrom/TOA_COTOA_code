function [xopt,yopt,oopt,res,jac]=bundletdoa_constant_offset(D,I,J,xt,yt,ot,debug);
% [xopt,yopt]=bundletoa(D,I,J,xt,yt,debug);
%

if nargin<7
  debug = 0;
end

for kkk = 1:50
    %kkk
    %keyboard;
    [res,jac]=calcresandjac(D,I,J,xt,yt,ot);
%     dz = -(jac\res);
    dz = -(jac'*jac+speye(size(jac,2)))\(jac'*res);
%     [u,s,v]=svd(full(jac),'econ');
%     kk = rank(full(jac));
%     u = u(:,1:(kk));
%     s = s(1:(kk),1:(kk));
%     v = v(:,1:(kk));
%     dz = -v*inv(s)*u'*res;
    [xtn,ytn,otn]=updatexy(xt,yt,ot,dz);
    [res2,~]=calcresandjac(D,I,J,xtn,ytn,otn);
%     aa = [norm(res) norm(res+jac*dz) norm(res2)];
%     bb = aa;
%     bb=bb-bb(2);
%     bb = bb/bb(1);
    cc = norm(jac*dz)/norm(res);
    % Check that the error actually gets smaller
    if norm(res)<norm(res2)
        % bad
        % check that the update is sufficiently big
        % otherwise it is maybe just numerical limitations
        if cc>1e-4
            % OK then it is probably just the linearization that
            % is not good enough for this large step size, decrease
            kkkk = 1;
            while (kkkk<50) && (norm(res)<norm(res2))
                dz = dz/2;
                [xtn,ytn,otn]=updatexy(xt,yt,ot,dz);
                [res2,~]=calcresandjac(D,I,J,xtn,ytn,otn);
                kkkk = kkkk+1;
            end
        end
    end
    if debug
        aa = [norm(res) norm(res+jac*dz) norm(res2)];
        bb = aa;
        bb=bb-bb(2);
        bb = bb/bb(1);
        cc = norm(jac*dz)/norm(res);
        %keyboard;
        aa
        bb
        cc
    end
    if norm(res2)<norm(res)
        xt = xtn;
        yt = ytn;
        ot = otn;
    else
%         disp([num2str(kkk) '  stalled']);
    end
end

xopt = xt;
yopt = yt;
oopt = ot;

function [res,jac]=calcresandjac(D,I,J,x,y,o);

nn = length(D);
m = size(x,2);
n = size(y,2);
V = x(:,I)-y(:,J);
Vt = V';
dd = sqrt(sum(V.^2,1))';
idd = 1./(D-o);
% idd = 1./(dd);
res = dd+o-D;
II = (1:length(I))';
JJ1 = (I-1)*3+1;
JJ2 = (I-1)*3+2;
JJ3 = (I-1)*3+3;
JJ4 = (J-1)*3+1+3*m;
JJ5 = (J-1)*3+2+3*m;
JJ6 = (J-1)*3+3+3*m;

VV1 = idd.*Vt(:,1);
VV2 = idd.*Vt(:,2);
VV3 = idd.*Vt(:,3);
VV4 = -idd.*Vt(:,1);
VV5 = -idd.*Vt(:,2);
VV6 = -idd.*Vt(:,3);
VV7 = ones(size(idd)); %=1
jac = sparse([II;II;II;II;II;II;(1:nn)'],[JJ1;JJ2;JJ3;JJ4;JJ5;JJ6;(3*m+3*n+1)*ones(size((1:nn)'))],[VV1;VV2;VV3;VV4;VV5;VV6;VV7],nn,3*m+3*n+1);


function [xny,yny,ony]=updatexy(x,y,o,dz);

m = size(x,2);
n = size(y,2);
dz1 = dz(1:(3*m));
dz2 = dz((3*m+1):end-1);
xny = x + reshape(dz1,3,m);
yny = y + reshape(dz2,3,n);
ony = o + dz(end);




