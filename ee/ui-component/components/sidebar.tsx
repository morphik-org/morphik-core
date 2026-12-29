/*
 * MorphikSidebarLocal - LOCAL DEVELOPMENT VERSION
 *
 * This sidebar is used by the local ui-component dev server via:
 * layout.tsx → ConnectedSidebar → MorphikSidebar
 *
 * Features:
 * - URL-based navigation (traditional Next.js routing)
 * - URI editing capability for local development
 * - Used for standalone development and testing
 *
 * Safe to modify for local dev features - does NOT affect cloud UI!
 * The cloud UI uses morphik-sidebar-stateful.tsx instead.
 */
"use client";

import * as React from "react";
import { BaseSidebar } from "@/components/sidebar-base";
import { createUrlNavigation } from "@/lib/navigation-utils";

interface MorphikSidebarProps {
  userProfile?: {
    name?: string;
    email?: string;
    avatar?: string;
    tier?: string;
  };
  onLogout?: () => void;
  onProfileNavigate?: (section: "account" | "billing" | "notifications") => void;
  onUpgradeClick?: () => void;
  showEditableUri?: boolean;
  connectionUri?: string | null;
  onUriChange?: (newUri: string) => void;
  showSettingsView?: boolean;
  onSettingsViewChange?: (show: boolean) => void;
  activeSettingsTab?: string;
  onSettingsTabChange?: (tab: string) => void;
}

export function MorphikSidebarLocal({
  userProfile,
  onLogout,
  onProfileNavigate,
  onUpgradeClick,
  showEditableUri = true,
  connectionUri,
  onUriChange,
  showSettingsView = false,
  onSettingsViewChange,
  activeSettingsTab = "api-keys",
  onSettingsTabChange,
}: MorphikSidebarProps) {
  const handleSettingsClick = React.useCallback(() => {
    if (typeof window !== "undefined") {
      sessionStorage.removeItem("settingsViewManuallyHidden");
    }
    onSettingsViewChange?.(true);
  }, [onSettingsViewChange]);

  const navigation = createUrlNavigation(handleSettingsClick);

  const handleUriChange = React.useCallback(
    (newUri: string) => {
      if (onUriChange) {
        // Pass URI as-is, let the context handle parsing
        onUriChange(newUri);
      }
    },
    [onUriChange]
  );

  return (
    <BaseSidebar
      userProfile={userProfile}
      onLogout={onLogout}
      onProfileNavigate={onProfileNavigate}
      onUpgradeClick={onUpgradeClick}
      showSettingsView={showSettingsView}
      onSettingsViewChange={onSettingsViewChange}
      activeSettingsTab={activeSettingsTab}
      onSettingsTabChange={onSettingsTabChange}
      navigation={navigation}
      showEditableUri={showEditableUri}
      connectionUri={connectionUri}
      onUriChange={handleUriChange}
      collapsible="icon"
    />
  );
}

// Backward-compatible alias for existing imports
export const MorphikSidebar = MorphikSidebarLocal;
