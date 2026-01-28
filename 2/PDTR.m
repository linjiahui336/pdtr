function [obj,iter_k,iiter_x,cputimes,dis,distar] = PDTR(x0,y0,fun,grad,hess,opts,mo,iter_max)

x = x0;
y = y0;
s = length(x);
iter_k = 1;
iiter_x = 0;
lambda = opts.lambda;
sigma = opts.sigma_pdtr;
Delta_x = opts.Delta;
W=opts.W;
rho = opts.rho;
obj = zeros(iter_max,1);
cputimes = zeros(iter_max,1);
dis = zeros(iter_max,1);
distar = zeros(iter_max,1);
obj(1) = (fun(x) + lambda*norm(x,1)-mo)/mo;
cputimes(1) = 0;
dis(1)=1;
distar(1)= 1;
theta =1;
%% 预测矫正
while iter_k <= iter_max && obj(iter_k) > opts.tol %obj(iter_k) > opts.tol
%开始计时
tic;   
    
%% 预测步
%获取关于xk的梯度
x_old = x;
    gx = grad(x);
    g_x = gx + lambda*y;
 y_old = y;   
%计算x的预测步
   if norm(g_x,2) <= 1e-3
       x_tilde = x;
   else
       [delta,Delta_x,inneriter_count_x,x_tilde,p,Hp] = xsubproblem(x,g_x,hess,Delta_x,opts);
   end
 %计算y的预测步
    xm = x_tilde + theta*p;
    ym = y+ sigma*lambda*xm;
    ynorm = max(1,abs(ym));
    y_tilde = ym./ynorm;
%% 矫正步
%xd = p;
gd = grad(x_tilde)-gx;
yd = y_tilde-y;
ud = [p;yd];
%%计算M_k(\tilde(u)^k-u^k)
M1 = Hp + gd + delta*p-lambda*yd;
M2 = -lambda*p+yd/sigma;
Md = [M1;M2];
%%计算步长\alpha_k
%WMd = W*Md;
if isequal(x_tilde, x) && isequal(y_tilde, y)
            alpha = 0;
        else       
           % alpha = (ud'*Md)/(Md'*WMd);
           alpha = (ud'*Md)/(Md'*Md);
end
        %u = [x;y] + rho*alpha*WMd;
        u = [x;y] + rho*alpha*Md;
    %%如果没有矫正步
        % u = [x_tilde;y_tilde];
            
    iter_k = iter_k + 1;
    iiter_x = iiter_x + inneriter_count_x;
    % 记录 CPU 时间
    elapsedTime = toc;
    x = u(1:s);
    y = u(s+1:end);
    cputimes(iter_k) = cputimes(iter_k - 1) + elapsedTime;
    obj(iter_k) = (fun(x) + lambda*norm(x,1) -mo)/mo;
    ud = [x-x_old;y-y_old];
    uds = [x-opts.xstar;y-opts.ystar];
    dis(iter_k) = ud'*ud;
    distar(iter_k) = uds'*uds;
end
end

%% x子问题的求解
function [delta,Delta_x,inneriter_count_x,x_tilde,p,Hp_out] = xsubproblem(x,g_x,hess,Delta_x,opts)
inneriter_count_x =0;
Lf = opts.Lf;
eta1 = opts.eta1;
eta2 = opts.eta2;
rconst = opts.c + opts.sigma_pdtr*opts.lambda^2;
Hp_out = zeros(size(x));
while true
    inneriter_count_x = inneriter_count_x + 1; % 增加计数器
  [break_case,p,Hp] = tCG(x, g_x, hess, Delta_x); 
   % 计算delta
   pxn = norm(p,2);
   if break_case ==3
       delta = 0;
   else
       delta = norm(g_x+Hp,2)/pxn;
   end
   % 判断收敛性条件
   r = Lf*pxn + rconst;
   if delta >= r
       x_tilde = x + p;
       Hp_out = Hp;
       break;
   end
Delta_x = 0.25*pxn;
end
% 更新信赖域半径
if delta >= eta2*r
    Delta_x = max(2.5*Delta_x, 2.5*pxn);
elseif delta >= eta1*r
   % Delta_x = Delta_x;
else
    Delta_x = max(0.25*Delta_x,0.75*pxn);
end
end