import os
from unittest.mock import patch

from django.contrib.auth.models import User
from django.core.management import call_command
from django.test import TestCase
from django.urls import reverse


class AdminPanelAuthorizationTests(TestCase):
    def setUp(self):
        self.regular_user = User.objects.create_user(
            username='regular_student',
            email='student@example.com',
            password='StrongPass!123',
            is_staff=False,
        )
        self.staff_user = User.objects.create_user(
            username='admin_staff',
            email='admin@example.com',
            password='StrongPass!123',
            is_staff=True,
        )

    def test_ordinary_user_cannot_access_admin_pages(self):
        self.client.force_login(self.regular_user)
        for url_name in (
            'admin_panel:dashboard',
            'admin_panel:users',
            'admin_panel:scans',
            'admin_panel:model_evaluation',
            'admin_panel:iot_overview',
        ):
            resp = self.client.get(reverse(url_name))
            self.assertEqual(resp.status_code, 403)

    def test_staff_user_can_access_admin_pages(self):
        self.client.force_login(self.staff_user)
        for url_name in (
            'admin_panel:dashboard',
            'admin_panel:users',
            'admin_panel:scans',
            'admin_panel:model_evaluation',
            'admin_panel:iot_overview',
        ):
            resp = self.client.get(reverse(url_name))
            self.assertEqual(resp.status_code, 200)

        # Toggle user active status
        toggle_resp = self.client.post(
            reverse('admin_panel:user_toggle_active', args=[self.regular_user.id])
        )
        self.assertRedirects(toggle_resp, reverse('admin_panel:users'))
        self.regular_user.refresh_from_db()
        self.assertFalse(self.regular_user.is_active)

        # Admin dashboard has no IoT tabs/cards and shows required footer
        dash = self.client.get(reverse('admin_panel:dashboard'))
        self.assertNotContains(dash, 'IoT Devices')
        self.assertContains(dash, '2026 FruitLife AI')

    def test_admin_login_flow(self):
        get_resp = self.client.get(reverse('admin_panel:login'))
        self.assertEqual(get_resp.status_code, 200)
        self.assertContains(get_resp, 'Admin Sign In')

        # Regular user rejected at admin login
        non_staff_resp = self.client.post(reverse('admin_panel:login'), {
            'username': 'regular_student',
            'password': 'StrongPass!123',
        })
        self.assertEqual(non_staff_resp.status_code, 200)
        self.assertContains(non_staff_resp, 'does not have Administrator privileges')

        # Staff user succeeds and redirects to admin dashboard
        staff_resp = self.client.post(reverse('admin_panel:login'), {
            'username': 'admin_staff',
            'password': 'StrongPass!123',
        })
        self.assertRedirects(staff_resp, reverse('admin_panel:dashboard'))

    def test_ensure_superuser_management_command(self):
        with patch.dict(os.environ, {
            'DJANGO_SUPERUSER_USERNAME': 'render_admin',
            'DJANGO_SUPERUSER_EMAIL': 'render_admin@example.com',
            'DJANGO_SUPERUSER_PASSWORD': 'RenderAdmin!Pass123',
        }):
            call_command('ensure_superuser')
            call_command('ensure_superuser')  # Idempotent on second call
        u = User.objects.get(username='render_admin')
        self.assertTrue(u.is_staff)
        self.assertTrue(u.is_superuser)
