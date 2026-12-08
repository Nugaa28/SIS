import {
  LayoutDashboard,
  ChartNoAxesCombined,
  Users,
  ShoppingBasket,
  TrendingUp,
  Settings,
} from "lucide-react";

import { NavLink } from "react-router-dom";

const navigation = [
  { label: "Overview", path: "/", icon: LayoutDashboard },
  { label: "Sales Analytics", path: "/sales", icon: ChartNoAxesCombined },
  { label: "Customer Segmentation", path: "/customers", icon: Users },
  { label: "Product Recommendation", path: "/recommendations", icon: ShoppingBasket },
  { label: "Sales Forecasting", path: "/forecasting", icon: TrendingUp },
];

export default function Sidebar() {
  return (
    <aside className="w-64 min-h-screen shrink-0 bg-slate-950 text-slate-300 p-5 flex flex-col">
      <div className="mb-10">
        <h1 className="text-2xl font-bold text-white tracking-tight">
          SIS<span className="text-cyan-400">.</span>
        </h1>
        <p className="text-xs text-slate-500 mt-1">
          Sales Intelligence System
        </p>
      </div>

      <p className="text-xs uppercase tracking-widest text-slate-500 mb-4">
        Main Menu
      </p>

      <nav className="space-y-2">
        {navigation.map((item) => {
          const Icon = item.icon;

          return (
            <NavLink
              key={item.path}
              to={item.path}
              end={item.path === "/"}
              className={({ isActive }) =>
                `w-full flex items-center gap-3 px-4 py-3 rounded-xl text-sm transition ${
                  isActive
                    ? "bg-cyan-500/15 text-cyan-400"
                    : "hover:bg-slate-800 hover:text-white"
                }`
              }
            >
              <Icon size={19} />
              {item.label}
            </NavLink>
          );
        })}
      </nav>

      <div className="mt-auto">
        <button className="flex items-center gap-3 px-4 py-3 text-sm hover:text-white">
          <Settings size={19} />
          Settings
        </button>

        <div className="border-t border-slate-800 mt-5 pt-5">
          <p className="text-xs text-slate-500">SIS Dashboard</p>
          <p className="text-xs text-slate-600 mt-1">Version 1.0.0</p>
        </div>
      </div>
    </aside>
  );
}
