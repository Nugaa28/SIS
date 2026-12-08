import { BrowserRouter, Routes, Route } from "react-router-dom";

import Sidebar from "./components/layout/Sidebar";
import Overview from "./pages/Overview";
import SalesAnalytics from "./pages/SalesAnalytics";
import CustomerSegmentation from "./pages/CustomerSegmentation";
import ProductRecommendation from "./pages/ProductRecommendation";
import Forecasting from "./pages/Forecasting";

function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-slate-50 flex">
        <Sidebar />

        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/sales" element={<SalesAnalytics />} />
          <Route path="/customers" element={<CustomerSegmentation />} />
          <Route path="/recommendations" element={<ProductRecommendation />} />
          <Route path="/forecasting" element={<Forecasting />} />
        </Routes>
      </div>
    </BrowserRouter>
  );
}

export default App;
