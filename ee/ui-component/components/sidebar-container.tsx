"use client";

import React from "react";
import { useMorphik } from "@/contexts/morphik-context";
import { MorphikSidebar } from "@/components/sidebar";
import { usePathname } from "next/navigation";
import { useSettingsContext } from "@/components/settings/settings-context";

export function SidebarContainer() {
  const { connectionUri, updateConnectionUri, userProfile, onLogout, onProfileNavigate, onUpgradeClick } = useMorphik();
  const pathname = usePathname();
  const { showSettingsView, setShowSettingsView, activeSettingsTab, setActiveSettingsTab } = useSettingsContext();

  // Ensure settings view is shown when on settings page
  React.useEffect(() => {
    if (pathname === "/settings") {
      // Clear any stale "manually hidden" state when navigating to settings from other pages
      const wasOnSettingsPage = sessionStorage.getItem("lastPage") === "/settings";
      const hasManuallyHidden = sessionStorage.getItem("settingsViewManuallyHidden") === "true";

      if (!wasOnSettingsPage) {
        // Coming from another page - always show settings view
        sessionStorage.removeItem("settingsViewManuallyHidden");
        setShowSettingsView(true);
      } else if (!hasManuallyHidden && !showSettingsView) {
        // Already on settings page and not manually hidden - show settings view
        setShowSettingsView(true);
      }
    }
    sessionStorage.setItem("lastPage", pathname);
  }, [pathname, showSettingsView, setShowSettingsView]);

  // Track when user manually hides settings view
  const handleSettingsViewChange = React.useCallback(
    (show: boolean) => {
      if (typeof window !== "undefined" && !show) {
        sessionStorage.setItem("settingsViewManuallyHidden", "true");
      } else if (typeof window !== "undefined" && show) {
        sessionStorage.removeItem("settingsViewManuallyHidden");
      }
      setShowSettingsView(show);
    },
    [setShowSettingsView]
  );

  return (
    <MorphikSidebar
      showEditableUri={true}
      connectionUri={connectionUri}
      onUriChange={updateConnectionUri}
      userProfile={userProfile}
      onLogout={onLogout}
      onProfileNavigate={onProfileNavigate}
      onUpgradeClick={onUpgradeClick}
      showSettingsView={showSettingsView}
      onSettingsViewChange={handleSettingsViewChange}
      activeSettingsTab={activeSettingsTab}
      onSettingsTabChange={setActiveSettingsTab}
    />
  );
}
