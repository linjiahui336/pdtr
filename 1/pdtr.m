%% the primal-dual trust region method
%%
function [xiter,yiter,grad_norm,cputimes,iter_k,iiter_x,iiter_y,dis,dis1] = pdtr(x,y,A,opts,iter_max,x_star,y_star)
%% merit function
[~,~,gradf,hessf] = fFunction(opts.N,opts.M1,opts.Ainer1); % f(x) 的函数值，梯度，海瑟阵
[~,~,gradg,hessg] = gFunction(opts.M,opts.M2,opts.Ainer2); % g(y) 的函数值，梯度，海瑟阵

 grad = @(x,y) (norm(gradf(x)+ A'*y,2)^2 + norm(gradg(y)-A*x,2)^2);
 %dis = @(x,y) (norm(x-opts.xend,2)^2 + norm(y-opts.yend,2)^2);

 %保存merit function values
 grad_norm = zeros(iter_max,1);
 %dis_norm = zeros(iter_max,1);
 cputimes = zeros(iter_max,1);
 dis = zeros(iter_max,1);
 dis1 = zeros(iter_max,1);
  dis1(1)=1;
 Win =opts.Win;
 W = opts.W;
 theta = opts.theta;
 rho = opts.rho;
 
 cputimes(1)=0;
 udiff = [x-x_star;y-y_star];
 dis(1)=udiff'*Win*udiff;
 %% 初始化
 lx = length(x); ly = length(y);
 Delta_x = opts.Deltax;
 Delta_y = opts.Deltay;

 xiter = zeros(lx,iter_max);  xiter(:,1)=x;
 yiter = zeros(ly,iter_max);  yiter(:,1)=y;  
 grad_norm(1) = grad(x,y);     
 %dis_norm(1) = dis(x,y);
 cputimes(1)=0;
 u = [x;y];   
 iter_k = 1;
 iiter_x = 0;
 iiter_y = 0;
 tolx2 = opts.TOLx^2;
 toly2 = opts.TOLy^2;
 %TOL = sqrt(tolx2+toly2);%停机准则
 gx = gradf(x);
    g_x = gx + A'*y;
    h_x = hessf(x);
%  % 创建图形
% figure;
% hold on;
% xlabel('iteration');
% ylabel('value');
% legend('Gradient Norm', 'Distance Norm');
% 
% % 初始化两个图形对象
% h1 = semilogy(nan, nan, '-o', 'LineWidth', 1.5, 'MarkerFaceColor', 'b');
% h2 = semilogy(nan, nan, '-o', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
%% 预测矫正

while iter_k <= iter_max && cputimes(iter_k)<30 %grad_norm(iter_k) >= 1e-15 %   % &&   %dis1(iter_k) > 1e-9
%开始计时
x_old = x;
tic;
    x = u(1:lx);
    y = u(lx+1:end);
% %获取关于xk的梯度
    gx = gradf(x);
    g_x = gx + A'*y;
    h_x = hessf(x);
%计算x的预测步
   if g_x'*g_x <= tolx2
       x_tilde = x;
   else
       [delta,Delta_x,x_tilde,inneriter_count_x,d,hd] = xsubproblem(x,g_x,h_x,Delta_x,opts);
   end

   
 %获取关于yk的梯度
   y_old = y;
   gy = gradg(y);
   Ad = A*d;
   g_y =  gy - A*x_tilde - theta*Ad;
   h_y = hessg(y);
 %计算y的预测步
 if g_y'*g_y <= toly2
       y_tilde = y;
 else
       [gamma,Delta_y,y_tilde,inneriter_count_y,s,hs] = ysubproblem(y,g_y,h_y,Delta_y,opts);
 end

    gxd = gx-gradf(x_tilde);
    gyd = gy-gradg(y_tilde);
    ud = [d;s];

 Mud = [delta*d-A'*s; -theta*Ad+gamma*s];
 Md = Mud + [hd+gxd;hs+gyd];
 WMd = W*Md;
 %计算矫正步步长alpha
        if isequal(x_tilde, x) && isequal(y_tilde, y)
            alpha = 0;
        else       
            alpha = (ud'*Md)/(Md'*WMd);
        end

        u = [x;y] + rho*alpha*WMd;
  
        
    %如果不带矫正步
    %u=[x_tilde;y_tilde];
    iter_k = iter_k+1;
    iiter_x = iiter_x + inneriter_count_x;
    iiter_y = iiter_y + inneriter_count_y; 
     
    elapsedTime = toc;
      
    cputimes(iter_k) = cputimes(iter_k - 1) + elapsedTime;
    ux = u(1:lx);
    uy = u(lx+1:end);
    grad_norm(iter_k) = grad(ux,uy);
    xiter(:,iter_k)=x;
    yiter(:,iter_k)=y;
    udiff1 = [ux-x_old;uy-y_old];
    udiff = [ux-x_star;uy-y_star];
    dis(iter_k) = udiff'*Win*udiff;
    dis1(iter_k) = udiff1'*udiff1;
 
end
cputimes = cputimes(1:iter_k);

dis = dis(1:iter_k);
end
%% x 子问题的求解
function [delta,Delta_x,x_tilde,inneriter_count_x,p,Hp] = xsubproblem(x,g_x,h_f,Delta_x,opts)
inneriter_count_x =0;
%Lf = opts.Lf;
Lf = 0.1;
const_r = opts.c + 0.5*opts.L;
eta1 = opts.eta1;
eta2 = opts.eta2;
while true
  inneriter_count_x = inneriter_count_x + 1; % 增加计数器
  [break_case,p,Hp] = tCG(x, g_x, h_f, Delta_x); 
   % 计算delta
   pxn = norm(p,2);
   if break_case ==3
       delta = 0;
   else
       delta = norm(g_x+Hp,2)/pxn;
   end
   % 判断收敛性条件
   r = Lf*pxn + const_r;
   if delta >= r
       x_tilde = x + p;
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

%% y 子问题的求解
function [gamma,Delta_y,y_tilde,inneriter_count_y,p,Hp] = ysubproblem(y,g_ybar,h_y,Delta_y,opts)
    inneriter_count_y =0;
   %Lg = opts.Lg;
   Lg=0.1;
const_r = opts.c + 0.5*opts.L;
eta1 = opts.eta1;
eta2 = opts.eta2;
while true
    inneriter_count_y =inneriter_count_y +1;
    [break_case,p,Hp] = tCG(y, g_ybar, h_y, Delta_y);  
    % 计算gamma
    pyn = norm(p,2);
    if break_case == 3
        gamma = 0;
    else
        gamma = norm(g_ybar+Hp,2)/pyn;
    end
    % 判断收敛性条件

    r = Lg*pyn + const_r;
    if gamma >= r
        y_tilde = y + p;
        break;
    end
    Delta_y = 0.25*pyn;   
end
% 更新信赖域半径
if gamma >= eta2*r
    Delta_y = max(2.5*Delta_y, 2.5*pyn);
elseif gamma >= eta1*r
   % Delta_y = Delta_y;
else
    Delta_y = max(0.25*Delta_y,0.75*pyn);
end

end